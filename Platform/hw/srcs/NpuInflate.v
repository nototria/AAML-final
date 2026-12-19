`timescale 1ns / 1ps

// Four lossless signed weights per cycle. A group starts with four
// two-bit tags, then four five-bit low fields. Tags 0/1 supply bit 5
// directly. Tags 2 and 3 take one and two more bits from the suffix.
// Each 128 x 512 tile is a separate little-endian stream.
module NpuInflate (
    input clk, input active,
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
    wire exhausted = ended && fill == 0;
    assign ready = !fill[6];

    // The longest group can touch three words. Leave space for one
    // arriving beat while advancing the window by zero, one or two.
    reg [31:0] a,b,c,d;
    reg [2:0] level;
    reg [4:0] offset;
    reg [13:0] index;
    reg finished;
    wire feed = fill != 0 && level < 4;
    always @(posedge clk) begin
        if (!active) begin
            head <= 0;
            tail <= 0;
            fill <= 0;
        end else begin
            if (read) begin
                fifo[tail] <= data;
                tail <= tail + 1'b1;
            end
            if (feed) head <= head + 1'b1;
            if (read != feed) fill <= read ? fill + 1'b1 : fill - 1'b1;
        end
    end
    // A two-word advance leaves an offset of at most three. Even
    // two buffered words then cover the group and the next header.
    wire available = level >= 3 || (level == 2 && !offset[4]);
    wire take = active && !finished && (available || exhausted);
    wire [95:0] aligned = {c,b,a} >> offset;
    function [1:0] extra;
        input [1:0] tag;
        begin
            extra = !tag[1] ? 2'd0 : tag[0] ? 2'd2 : 2'd1;
        end
    endfunction
    // Look ahead to the next group header while aligning this one.
    // The length calculation then starts from registered tags instead
    // of a 32-way barrel shifter on the window control path.
    reg [7:0] tags;
    wire [2:0] lo = {1'b0,extra(tags[1:0])} + {1'b0,extra(tags[3:2])};
    wire [2:0] hi = {1'b0,extra(tags[5:4])} + {1'b0,extra(tags[7:6])};
    wire [3:0] suffix_bits = {1'b0,lo} + {1'b0,hi};
    wire [15:0] peek = aligned[43:28] >> suffix_bits;
    wire [6:0] advance = {2'b0,offset} + 7'd28 + {3'd0,suffix_bits};
    wire [1:0] pop = take ? advance[6:5] : 0;
    // Append before shifting, including when a lone beat is consumed.
    wire [31:0] next_a = feed && level == 0 ? incoming : a;
    wire [31:0] next_b = feed && level == 1 ? incoming : b;
    wire [31:0] next_c = feed && level == 2 ? incoming : c;
    wire [31:0] next_d = feed && level == 3 ? incoming : d;
    // A decode ends with zero to 31 padding bits. Delay the tail
    // check one stage to keep it off the buffer control path.
    reg emit, check_end, extra_words;
    reg [7:0] remaining;
    reg [35:0] group;
    always @(posedge clk) begin
        emit <= take;
        if (!active) begin
            offset <= 0;
            level <= 0;
            index <= 0;
            finished <= 0;
            error <= 0;
        end else begin
            a <= pop[1] ? next_c : pop[0] ? next_b : next_a;
            b <= pop[1] ? next_d : pop[0] ? next_c : next_b;
            c <= |pop ? next_d : next_c;
            d <= next_d;
            level <= level + {2'd0,feed} - {1'd0,pop};
            if (emit && (remaining[7] ||
                    (check_end && (extra_words || |remaining[6:5]))))
                error <= 1;
            if (feed && level == 0 && index == 0) tags <= incoming[7:0];
            if (take) begin
                group <= aligned[35:0];
                tags <= peek[7:0];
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
    assign start[1] = {1'b0,extra(group[1:0])};
    assign start[2] = {1'b0,extra(group[1:0])} + {1'b0,extra(group[3:2])};
    assign start[3] = {1'b0,extra(group[1:0])} + {1'b0,extra(group[3:2])} + {1'b0,extra(group[5:4])};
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
