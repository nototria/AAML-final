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
    assign insert_mask = 4'b0001 << count[1:0];

    // Weight panels are aligned to 1024 bytes. A run may span at most
    // 32 features (16 bytes each), without crossing a 512-byte boundary.
    reg [11:0] runs;
    reg [10:0] run_start;
    reg [4:0] run_len;
    reg extend_run;
    wire extend = extend_run && channel[4:0] != 0;
    wire [10:0] next_start = extend ? run_start : channel;
    wire [4:0] next_len = extend ? run_len + 1'b1 : 0;
    wire [10:0] run_addr = runs[10:0] - {10'b0,extend};
    (* ram_style="block" *) reg [15:0] ranges [0:2047];
    always @(posedge clk) begin
        if (begin_first) begin
            channel <= 0;
            count <= 0;
            nonzero <= 0;
            runs <= 0;
            extend_run <= 0;
        end else if (first_valid) begin
            nonzero <= !complete && take;
            if (complete) begin
                channel <= channel + 1'b1;
                extend_run <= take;
                if (take) begin
                    count <= count + 1'b1;
                    if (!extend) runs <= runs + 1'b1;
                    run_start <= next_start;
                    run_len <= next_len;
                    ranges[run_addr] <= {next_start,next_len};
                end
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
    wire [9:0] words = count[11:2] + {9'b0,|count[1:0]};
    // Spill storage starts at channel 1536. Its seven-bit word
    // index wraps to zero there and ends at 127 for a full list.
    wire has_spill = count > 12'd1536;
    wire [11:0] last_channel = count - 12'd1;
    wire [6:0] last_spill = last_channel[8:2];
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

    // Stream all 32 panels as a single sequence. Each half of the shared
    // table holds a full 16-column panel even if all features are active.
    // Prefetch across output tile boundaries while the array drains.
    reg [5:0] filled, used;
    // AXI read responses are ordered. Permit the next panel's requests
    // to overlap the last responses of its predecessor without ever
    // reserving a third panel or writing into a bank still being read.
    reg [5:0] reserved;
    reg [11:0] issued;
    reg [12:0] returned;
    reg [15:0] range_word;
    reg range_valid;
    wire space = reserved == used || reserved == used + 1'b1;
    wire fill_last = {1'b0,returned} == {count,2'd0} - 14'd1;
    assign req = stream && range_valid && reserved < 32 && space && count != 0;
    assign address = weights + {12'd0,reserved[4:0],range_word[15:5],4'd0};
    assign length = {1'b0,range_word[4:0],2'b11};
    always @(posedge clk) begin
        range_word <= ranges[issued[10:0]];
        range_valid <= stream && !grant;
        if (start || !rst_n) begin
            filled <= 0;
            reserved <= 0;
            issued <= 0;
            returned <= 0;
        end else if (stream) begin
            if (grant) begin
                if (issued == runs-1'b1) begin
                    reserved <= reserved + 1'b1;
                    issued <= 0;
                end else issued <= issued + 1'b1;
            end
            if (count == 0) filled <= 32;
            else if (read) begin
                returned <= fill_last ? 13'd0 : returned + 1'b1;
                if (fill_last) filled <= filled + 1'b1;
            end
        end
    end
    // Bank by compressed feature modulo four. A read selects one
    // output channel from four parallel 32-bit words.
    assign ram_we = spill ? 4'b1 << count[1:0] :
                    read ? 4'b1 << returned[3:2] : 4'd0;
    assign ram_wr = spill ? {count[8:2],row[6:2]} :
                    {returned[1:0],filled[0],returned[12:4]};
    assign ram_data = spill ? (single_row ? {4{value}} : {value,row_bytes}) : rdata;

    reg [6:0] y;
    reg [8:0] x;
    reg [6:0] pause;
    // The active count is constant during the projection. Set the
    // last word and row spacing once so each column only needs an
    // equality test. Empty panels still issue one all-zero word.
    wire [9:0] width = count == 0 ? 10'd1 : words;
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
    wire go = running && !tile_end && used < filled && pause == 0;
    wire finish_word = x == last_word;
    assign ram_rd = copy ? cursor :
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
                    if (&y[3:0]) used <= used + 1'b1;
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
    wire [3:0] valid_lanes = count == 0 ? 4'h0 : !last_k || count[1:0] == 0 ? 4'hf : (4'b1 << count[1:0])-1'b1;
    genvar j;
    generate for (j=0;j<4;j=j+1) begin : unpad
        wire pad = !valid_lanes[j];
        assign weight[8*j+:8] = pad ? 8'd0 : ram_out[8*j+:8];
    end endgenerate
endmodule
