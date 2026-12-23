`timescale 1ns / 1ps

// Four lossless signed weights per cycle. The first word supplies
// tags for groups 0 to 3. Each group carries the tags for four groups
// ahead, then four five-bit low fields. Tags 0/1 supply bit 5
// directly. Tags 2 and 3 take one and two more bits from the suffix.
// Each 128 x 512 tile is a separate little-endian stream.
module NpuInflate (
    input clk, input active, input split,
    input read, input [31:0] data, input ended, output ready,
    output reg valid, output reg [31:0] weights, output reg error
);
    // Buffer DDR runs independently of group boundaries. A decoder
    // that throttles an AXI burst at every short group cannot carry
    // the saved beats across gaps in the memory response.
    (* ram_style="distributed" *) reg [31:0] fifo [0:63];
    reg [5:0] head, tail;
    reg [6:0] fill;
    wire [31:0] incoming = fifo[head];
    // Track occupancy separately so the shifter and end-of-stream
    // decision do not need a reduction of the FIFO count.
    reg nonempty;
    wire exhausted = ended && !nonempty;
    assign ready = !fill[6];

    // The longest group can touch three words. Leave space for one
    // arriving beat while advancing the window by zero, one or two.
    reg [31:0] a,b,c,d;
    reg [2:0] level;
    reg [4:0] offset;
    reg [13:0] index;
    reg finished;
    reg loaded, primed, started;
    wire feed = nonempty && level < 4;
    wire append = feed && loaded;
    always @(posedge clk) begin
        if (!active) begin
            head <= 0;
            tail <= 0;
            fill <= 0;
            nonempty <= 0;
        end else begin
            if (read) begin
                fifo[tail] <= data;
                tail <= tail + 1'b1;
            end
            if (feed) head <= head + 1'b1;
            if (read) nonempty <= 1;
            else if (feed) nonempty <= fill != 1;
            if (read != feed) fill <= read ? fill + 1'b1 : fill - 1'b1;
        end
    end
    // A two-word advance leaves an offset of at most three. Even
    // two buffered words then cover the entire group.
    wire available = level >= 3 || (level == 2 && !offset[4]);
    wire take = active && started && !finished && (available || exhausted);
    wire [95:0] aligned = {c,b,a} >> offset;
    function [1:0] extra;
        input [1:0] tag;
        begin
            extra = !tag[1] ? 2'd0 : tag[0] ? 2'd2 : 2'd1;
        end
    endfunction
    // Compute the group's end one cycle ahead and its length two
    // cycles ahead. The word shifter can then use registered controls.
    reg [31:0] tags;
    reg [5:0] length;
    reg [6:0] advance;
    wire [7:0] early = !primed ? tags[7:0] : !started ? tags[15:8] : tags[23:16];
    wire [3:0] suffix_bits = {2'b0,extra(early[1:0])} + {2'b0,extra(early[3:2])} +
                             {2'b0,extra(early[5:4])} + {2'b0,extra(early[7:6])};
    always @(posedge clk) begin
        if (!active) begin
            loaded <= 0;
            primed <= 0;
            started <= 0;
        end else begin
            if (feed && !loaded) begin
                tags <= incoming;
                loaded <= 1;
            end
            if (loaded && (!started || take)) begin
                primed <= 1;
                started <= primed;
                length <= 6'd28 + {2'd0,suffix_bits};
                advance <= {2'b0,(started ? advance[4:0] : 5'd0)} + {1'b0,length};
            end
            if (take) tags <= {aligned[7:0],tags[31:8]};
        end
    end
    wire [1:0] pop = take ? advance[6:5] : 0;
    // Append before shifting, including when a lone beat is consumed.
    wire [31:0] next_a = append && level == 0 ? incoming : a;
    wire [31:0] next_b = append && level == 1 ? incoming : b;
    wire [31:0] next_c = append && level == 2 ? incoming : c;
    wire [31:0] next_d = append && level == 3 ? incoming : d;
    // A decode ends with zero to 31 padding bits. Delay the tail
    // check one stage to keep it off the buffer control path.
    reg emit, check_end, extra_words;
    reg [7:0] remaining;
    reg [35:0] group;
    always @(posedge clk) begin
        // Only emit makes a group observable. Capture the data
        // unconditionally so take controls a single valid bit.
        group <= {aligned[35:8],tags[7:0]};
        emit <= take;
        if (!active) begin
            offset <= 0;
            level <= 0;
            // A split tile omits four columns of 128 groups each.
            index <= split ? 14'd512 : 14'd0;
            finished <= 0;
            error <= 0;
        end else begin
            a <= pop[1] ? next_c : pop[0] ? next_b : next_a;
            b <= pop[1] ? next_d : pop[0] ? next_c : next_b;
            c <= |pop ? next_d : next_c;
            d <= next_d;
            level <= level + {2'd0,append} - {1'd0,pop};
            if (emit && (remaining[7] ||
                    (check_end && (extra_words || |remaining[6:5]))))
                error <= 1;
            if (take) begin
                offset <= advance[4:0];
                index <= index + 1'b1;
                finished <= &index;
                // Only an exhausted, malformed stream can underflow.
                // Finish all groups and let the CPU retry on error.
                check_end <= &index;
                extra_words <= !exhausted;
                remaining <= {level,5'd0} - {1'b0,advance};
            end
        end
    end

    wire [2:0] start [0:3];
    assign start[0] = 0;
    reg [2:0] split1,split2,split3;
    always @(posedge clk) begin
        split1 <= {1'b0,extra(tags[1:0])};
        split2 <= {1'b0,extra(tags[1:0])} + {1'b0,extra(tags[3:2])};
        split3 <= {1'b0,extra(tags[1:0])} + {1'b0,extra(tags[3:2])} +
                  {1'b0,extra(tags[5:4])};
    end
    assign start[1] = split1;
    assign start[2] = split2;
    assign start[3] = split3;
    genvar i;
    generate for (i=0;i<4;i=i+1) begin : lane
        wire [1:0] tag = group[2*i +: 2];
        wire [4:0] low = group[8+5*i +: 5];
        wire [7:0] suffix = group[35:28] >> start[i];
        wire [2:0] high = !tag[1] ? {2'b00,tag[0]} :
                           tag[0] ? {1'b1,suffix[1:0]} : {2'b01,suffix[0]};
        // Invert zigzag. Negative weights have odd codes.
        always @(posedge clk)
            weights[8*i +: 8] <= {1'b0,high,low[4:1]} ^ {8{low[0]}};
    end endgenerate
    always @(posedge clk) valid <= active && emit;
endmodule
