`timescale 1ns / 1ps

// The first projection emits 2048 columns in order. Pack a column at
// the next available index and advance that index only if some valid
// row differs from the INT8 zero point. A discarded column is overwritten.
// Keep a list of contiguous active ranges for the second projection.
module NpuFfn (
    input clk, input rst_n,
    input begin_first, input first_valid, input single_row,
    input [6:0] row, input [7:0] value,
    output insert, output [8:0] insert_word, output [3:0] insert_mask,
    input copy, output copy_done,
    output restore, output [6:0] restore_row, output [8:0] restore_word,

    input start, input stream, input running, input [31:0] weights,
    input dual_width, input triple_width,
    output req, input grant, output [31:0] address, output [7:0] length,
    input read, input [31:0] rdata,
    output [3:0] ram_we, output [11:0] ram_wr, output [31:0] ram_data,
    output [13:0] ram_rd, input [31:0] ram_out,

    output step, output first_k, output last_k, output [8:0] k_word,
    output [6:0] col, output [31:0] weight
);
    reg [10:0] channel;
    reg [11:0] count;
    reg nonzero;
    wire take = nonzero || (row < 125 && value != 8'h80);
    wire complete = first_valid && (single_row || &row);
    wire overflow = count >= 1536;
    assign insert = first_valid && !overflow;
    assign insert_word = 9'd128 + count[10:2];
    // Initialize every remaining byte on the first write to a word.
    // Later columns overwrite only the unused suffix. Even an empty
    // projection reads defined activations when multiplying by zero.
    assign insert_mask = 4'hf << count[1:0];

    // Preserve an activity bit for each input channel. When reads
    // span a short gap, only active channels enter the panel buffer.
    reg [30:0] activity;
    (* ram_style="distributed" *) reg [31:0] masks [0:63];
    always @(posedge clk) begin
        if (begin_first) begin
            channel <= 0;
            count <= 0;
            nonzero <= 0;
        end else if (first_valid) begin
            nonzero <= !complete && take;
            if (complete) begin
                channel <= channel + 1'b1;
                if (take) count <= count + 1'b1;
                activity <= {take,activity[30:1]};
                if (&channel[4:0])
                    masks[channel[10:5]] <= {take,activity};
            end
        end
    end

    // The source uses the first 128 words of each activation bank.
    // Hold any excess beyond 1536 live features in the LayerNorm table,
    // then copy them back once the source is no longer needed.
    reg [23:0] row_bytes;
    wire spill = first_valid && overflow && (single_row || &row[1:0]);
    always @(posedge clk) row_bytes <= {value,row_bytes[23:8]};
    reg [13:0] cursor;
    reg [3:0] copy_valid;
    reg [13:0] cp0, cp1, cp2, cp3;
    // Once count stops changing, all projection bounds are stable well
    // before the next command. Keep carry chains out of the issue path.
    reg [9:0] words;
    reg [12:0] last_beat;
    reg [6:0] last_spill;
    reg wide, stripe64;
    reg has_spill, nonempty;
    reg [3:0] last_lanes;
    wire [8:0] last_channel = count[8:0] - 9'd1;
    always @(posedge clk) begin
        words <= count[11:2] + {9'b0,|count[1:0]};
        // Select the wider stripes only after the expansion has settled.
        wide <= dual_width && count <= 12'd1024;
        // At <=256 active features, a 32-output panel has at most
        // half as many read beats as clocks spent draining 128 rows.
        // Start it sooner. Single-row commands benefit from wide reads.
        stripe64 <= dual_width && triple_width && count <= 12'd512 &&
                    (single_row || count > 12'd256);
        last_beat <= (stripe64 ? {count[8:0],4'b0000} :
                      wide ? {count[9:0],3'b000} : {count[10:0],2'b00}) - 1'b1;
        last_spill <= last_channel[8:2];
        has_spill <= count > 12'd1536;
        nonempty <= count != 0;
        last_lanes <= count[1:0] == 0 ? 4'hf : (4'b1 << count[1:0])-1'b1;
    end
    // Spill storage starts at channel 1536. Its seven-bit word
    // index wraps to zero there and ends at 127 for a full list.
    // The expansion is complete before copy starts. Stop at the
    // final occupied word, then drain the four response stages.
    reg copied;
    wire copy_next = copy && has_spill && !copied;
    always @(posedge clk) begin
        if (!copy || !rst_n) begin
            cursor <= 0;
            copied <= 0;
        end else if (copy_next) begin
            cursor <= cursor + (single_row ? 14'd128 : 14'd1);
            if (cursor[13:7] == last_spill && (single_row || &cursor[6:0]))
                copied <= 1;
        end
        cp0 <= cursor;
        cp1 <= cp0;
        cp2 <= cp1;
        cp3 <= cp2;
        copy_valid <= rst_n ? {copy_valid[2:0],copy_next} : 0;
    end
    assign copy_done = !copy_next && copy_valid == 0;
    assign restore = copy_valid[3];
    assign restore_row = cp3[6:0];
    assign restore_word = {2'd0,cp3[13:7]};

    // Each 32 KiB panel holds 16, 32 or 64 outputs depending on
    // how many input features survived the zero-point check.
    wire [5:0] units = stripe64 ? 6'd4 : wide ? 6'd2 : 6'd1;
    reg [5:0] filled, used;
    // AXI read responses are ordered. Permit the next panel's requests
    // to overlap the last responses of its predecessor without ever
    // reserving a third panel or writing into a bank still being read.
    reg [5:0] reserved;
    reg [9:0] issued;
    wire [15:0] tight_word, small_word, medium_word, large_word;
    wire [9:0] tight_last, small_last, medium_last, large_last;
    FfnRanges #(.GAP(0)) tight(clk, rst_n, begin_first, complete, take,
        channel, issued, tight_word, tight_last);
    FfnRanges #(.GAP(1),.LIMIT(3)) small_gaps(clk, rst_n, begin_first, complete, take,
        channel, issued, small_word, small_last);
    FfnRanges #(.GAP(2),.LIMIT(5)) medium_gaps(clk, rst_n, begin_first, complete, take,
        channel, issued, medium_word, medium_last);
    FfnRanges #(.GAP(5)) large_gaps(clk, rst_n, begin_first, complete, take,
        channel, issued, large_word, large_last);

    // Estimate service time per outstanding burst. A registered AXI
    // address can wait for the target after the panel grant, so round
    // the grant count down to 2, 4 or 8. Count longer response gaps
    // separately to catch contention after the initial read.
    // The two intermediate lists join holes at the end of short runs.
    // Long runs already cover the latency of subsequent requests.
    // Change lists only between panels. All lists produce the same
    // useful weights in the same order, regardless of backpressure.
    reg [1:0] mode, preference;
    reg [9:0] samples;
    // Ignore the first idle cycle in each gap. Repeated short AXI
    // bubbles are a weaker signal than waiting for the next burst.
    reg [9:0] gaps;
    reg [7:0] latency;
    reg [3:0] capacity;
    reg stalled;
    reg [9:0] last_run;
    wire [7:0] per_read = capacity[3] ? {3'd0,latency[7:3]} :
                          capacity[2] ? {2'd0,latency[7:2]} :
                                        {1'b0,latency[7:1]};
    reg slow, slower, slowest;
    always @(posedge clk) begin
        stalled <= !read;
        slow    <= per_read >= (wide ? 12 : 9);
        slower  <= per_read >= (wide ? 20 : 12);
        slowest <= per_read >= (wide ? 32 : 24);
        if (start || !rst_n) begin
            preference <= 0;
            samples <= 0;
            gaps <= 0;
            capacity <= 0;
            latency <= 0;
        end else if (stream && !samples[9] && !stripe64) begin
            if (samples == 0) begin
                if (grant) capacity <= capacity + 1'b1;
                if (capacity != 0 && !(&latency)) latency <= latency + 1'b1;
            end
            if (read) samples <= samples + 1'b1;
            if (samples != 0 && !read && stalled && !(&gaps)) gaps <= gaps + 1'b1;
            if (samples == 511 && read)
                preference <= slowest || gaps >= 992 ? 3 :
                              slower || gaps >= 640 ? 2 :
                              slow || gaps >= 160 ? 1 : 0;
        end
    end
    reg [12:0] returned;
    reg useful;
    reg [15:0] range_word;
    reg lookup_valid, range_valid, request_valid, space;
    reg [31:0] next_address;
    reg [7:0] next_length;
    // In a 64-output panel each feature consumes 16 bus beats. Keep
    // bursts within a single aligned KiB, including the 256-beat case.
    // The range length is encoded as the number of features minus one.
    reg second_half, split;
    wire [4:0] last_pos = range_word[9:5] + range_word[4:0];
    wire crosses_half = !range_word[9] && last_pos[4];
    wire [4:0] pos64 = second_half ? 5'd16 : range_word[9:5];
    wire [3:0] len64 = second_half ? last_pos[3:0] :
                       crosses_half ? ~range_word[8:5] : range_word[3:0];
    // A panel covers 1, 2 or 4 units of 32 KiB. Its address is
    // independent of the current run. Compute the high carry candidate
    // while reading the range memories. Each offset is below 128 KiB.
    wire [16:0] run_offset =
        stripe64 ? {range_word[15:10],pos64,6'd0} :
        wide ? {1'b0,range_word[15:5],5'd0} :
               {2'd0,range_word[15:5],4'd0};
    reg [31:0] panel_base;
    reg [14:0] high_next;
    wire [17:0] low_sum = {1'b0,panel_base[16:0]} + {1'b0,run_offset};

    // At most two panels can be reserved. The low two bits of the
    // panel numbers differ by two exactly when both banks are full.
    wire [3:0] different = reserved[3:0] ^ used[3:0];
    wire full = stripe64 ? different[3:2] == 2 :
                wide ? different[2:1] == 2 : different[1:0] == 2;
    wire fill_last = returned == last_beat;
    assign req = request_valid && space;
    assign address = next_address;
    assign length = next_length;
    reg [10:0] first_channel;
    // Even the shortest run supplies four data beats. Use those clocks
    // to fetch the next range and add the panel offset in separate stages.
    always @(posedge clk) begin
        case (mode)
            1: begin range_word <= small_word; last_run <= small_last; end
            2: begin range_word <= medium_word; last_run <= medium_last; end
            3: begin range_word <= large_word; last_run <= large_last; end
            default: begin range_word <= tight_word; last_run <= tight_last; end
        endcase
        lookup_valid <= stream && !grant;
        range_valid <= lookup_valid && stream && !grant;
        first_channel <= stripe64 ? {range_word[15:10],pos64} : range_word[15:5];
        request_valid <= rst_n && range_valid && stream && !grant;
        space <= nonempty && !reserved[5] && !full;
        panel_base <= weights + {10'd0,stripe64,wide && !stripe64,reserved[4:0],15'd0};
        high_next <= panel_base[31:17] + 1'b1;
        next_address <= {low_sum[17] ? high_next : panel_base[31:17],low_sum[16:0]};
        split <= stripe64 && crosses_half && !second_half;
        next_length <= stripe64 ? {len64,4'b1111} :
                       wide ? {range_word[4:0],3'b111} : {1'b0,range_word[4:0],2'b11};
        if (start || !rst_n) begin
            mode <= 0;
            filled <= 0;
            reserved <= 0;
            second_half <= 0;
            issued <= 0;
            returned <= 0;
        end else if (stream) begin
            if (grant) second_half <= split;
            if (grant && !split) begin
                if (issued == last_run) begin
                    mode <= preference;
                    reserved <= reserved + units;
                    issued <= 0;
                end else issued <= issued + 1'b1;
            end
            if (!nonempty) filled <= 32;
            else if (useful) begin
                returned <= fill_last ? 13'd0 : returned + 1'b1;
                if (fill_last) filled <= filled + units;
            end
        end
    end
    // Each ordered AXI response uses the same feature mask as the
    // expansion. There are at most eight outstanding requests. Delay
    // the data while selecting one activity bit for each weight stripe.
    (* ram_style="distributed" *) reg [18:0] requests [0:15];
    reg [3:0] head, tail;
    reg [7:0] beat;
    wire [18:0] descriptor = requests[head];
    wire [4:0] delta = stripe64 ? {1'b0,beat[7:4]} :
                       wide ? beat[7:3] : beat[6:2];
    reg [31:0] live, data_q, payload;
    reg [4:0] position;
    reg valid_q;
    always @(posedge clk) begin
        if (grant) requests[tail] <= {first_channel,length};
        if (start || !rst_n) begin
            head <= 0;
            tail <= 0;
            beat <= 0;
        end else begin
            if (grant) tail <= tail + 1'b1;
            if (read) begin
                if (beat == descriptor[7:0]) begin
                    head <= head + 1'b1;
                    beat <= 0;
                end else beat <= beat + 1'b1;
            end
        end
        live <= masks[descriptor[18:13]];
        position <= descriptor[12:8] + delta;
        data_q <= rdata;
        payload <= data_q;
        valid_q <= rst_n && !start && read;
        useful <= rst_n && !start && valid_q && live[position];
    end

    // Bank by compressed feature modulo four. A read selects one
    // output channel from four parallel 32-bit words.
    wire [1:0] write_bank = stripe64 ? returned[5:4] :
                            wide ? returned[4:3] : returned[3:2];
    assign ram_we = spill ? insert_mask :
                    useful ? 4'b1 << write_bank : 4'd0;
    assign ram_wr = spill ? {count[8:2],row[6:2]} :
                    stripe64 ? {returned[3:0],filled[2],returned[12:6]} :
                    wide ? {returned[2:0],filled[1],returned[12:5]} :
                    {returned[1:0],filled[0],returned[12:4]};
    assign ram_data = spill ? (single_row ? {4{value}} : {value,row_bytes}) : payload;

    reg [6:0] y;
    reg [8:0] x;
    reg [6:0] pause;
    // The active count is constant during the projection. Set the
    // last word and row spacing once so each column only needs an
    // equality test. Empty panels still issue one all-zero word.
    wire [9:0] width = nonempty ? words : 10'd1;
    reg [8:0] last_word;
    reg [6:0] row_gap;
    always @(posedge clk) begin
        if (start) begin
            last_word <= width[8:0] - 1'b1;
            row_gap <= (single_row || width >= 128) ? 7'd0 : 7'd0 - width[6:0];
        end
    end
    // Stop issuing work at each 128th column until the next tile.
    reg tile_end;
    wire go = running && !tile_end && used != filled && pause == 0;
    wire finish_word = x == last_word;
    assign ram_rd = copy ? cursor :
                    stripe64 ? {y[5:2],used[2],x[6:0],y[1:0]} :
                    wide ? {y[4:2],used[1],x[7:0],y[1:0]} :
                    {y[3:2],used[0],x[8:0],y[1:0]};
    always @(posedge clk) begin
        if (!running || start) tile_end <= 0;
        // The last eight panels are written in 32-column pieces.
        else if (go && finish_word && (&y || (&used[4:3] && &y[4:0]))) tile_end <= 1;
        if (start) begin
            x <= 0;
            y <= 0;
            used <= 0;
            pause <= 0;
        end else if (!running) begin
            pause <= 0;
        end else begin
            if (pause != 0) pause <= pause - 1'b1;
            if (go) begin
                x <= x + 1'b1;
                if (finish_word) begin
                    x <= 0;
                    y <= y + 1'b1;
                    if (&y[3:0] && (!wide || y[4]) && (!stripe64 || y[5]))
                        used <= used + units;
                    pause <= row_gap;
                end
            end
        end
    end

    // Match the four registered stages of the shared table. Odd channel
    // counts get zero weights on unused lanes. An empty list produces bias.
    reg [8:0] x0,x1,x2,x3;
    reg [6:0] y0,y1,y2,y3;
    reg [3:0] valid_d,first_d,last_d;
    always @(posedge clk) begin
        valid_d <= rst_n ? {valid_d[2:0],go} : 0;
        first_d <= {first_d[2:0],x == 0};
        last_d <= {last_d[2:0],finish_word};
        x0 <= x + 9'd128; x1 <= x0; x2 <= x1; x3 <= x2;
        y0 <= y; y1 <= y0; y2 <= y1; y3 <= y2;
    end
    assign step = valid_d[3];
    assign first_k = first_d[3];
    assign last_k = last_d[3];
    assign k_word = x3;
    assign col = y3;
    wire [3:0] valid_lanes = !nonempty ? 4'h0 : last_k ? last_lanes : 4'hf;
    genvar j;
    generate for (j=0;j<4;j=j+1) begin : unpad
        wire pad = !valid_lanes[j];
        assign weight[8*j+:8] = pad ? 8'd0 : ram_out[8*j+:8];
    end endgenerate
endmodule

// Build an ordered list of active ranges within each aligned group of
// 32 channels. Short holes can be fetched as part of a single burst.
// The densest list has 16 disjoint ranges per group, or 1024 in total.
module FfnRanges #(parameter GAP=0, parameter LIMIT=31) (
    input clk, input rst_n, input begin_first, input complete, input take,
    input [10:0] channel, input [9:0] issued,
    output reg [15:0] range_word, output reg [9:0] last_run
);
    reg [GAP:0] recent;
    wire [GAP+1:0] shifted = {recent,take};
    reg [10:0] previous;
    reg [9:0] runs;
    // Track span separately: a gap may extend only a short run.
    // Consecutive active features are always combined.
    reg [LIMIT-1:0] starts;
    wire extend = recent[0] || (|recent && (LIMIT == 31 || (|starts)));
    wire [LIMIT:0] started = {starts, take && !extend};
    wire [10:0] first = extend ? previous : channel;
    wire [4:0] distance = channel[4:0] - first[4:0];
    reg write;
    reg [9:0] index;
    reg [15:0] data;
    (* ram_style="block" *) reg [15:0] ranges [0:1023];
    always @(posedge clk) begin
        if (begin_first) begin
            recent <= 0;
            starts <= 0;
            runs <= 0;
        end else if (complete) begin
            recent <= (&channel[4:0]) ? 0 : shifted[GAP:0];
            starts <= started[LIMIT-1:0];
            if (take && !extend) begin
                previous <= channel;
                runs <= runs + 1'b1;
            end
        end
        write <= rst_n && !begin_first && complete && take;
        index <= extend ? runs - 1'b1 : runs;
        data <= {first,distance};
        last_run <= runs - 1'b1;
        if (write) ranges[index] <= data;
        range_word <= ranges[issued];
    end
endmodule
