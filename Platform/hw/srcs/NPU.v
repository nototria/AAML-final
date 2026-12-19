`timescale 1ns / 1ps

// Blocking CUSTOM-0 accelerator. Commands 8-11 configure operands,
// 12 runs matrix multiplication, 13 runs residual addition and LayerNorm,
// 14 loads a gather index, 15 applies quantized softmax, and
// 16 returns a mask of attention heads with provably tied scores.

module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    //output  [3:0] M_AXI_AWID,
    output reg [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output reg M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output reg [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output reg M_AXI_WLAST,
    output reg M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    //input [3:0] M_AXI_BID,
    input [1:0] M_AXI_BRESP,
    //input [15:0] M_AXI_BUSER,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    //output  [3:0] M_AXI_ARID,
    output reg [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output reg M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_WSTRB   = 4'b1111;
    assign M_AXI_BREADY  = 1'b1;

    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    localparam IDLE=0, START_X=1, READ_X=2, TILE=3, READ_BIAS=4,
               START_MAC=5, MAC=6, DRAIN=7, STORE=8, FINISH=9,
               NORM_START=10, NORM_PARAMS=11, A_START=12, A_READ=13,
               B_START=14, B_READ=15, NORM=16, SUM_V=17, MAP_START=20, MAP_READ=21,
               SCORES_START=22, SCORES=23, WAIT_TILE=24, NEXT_TILE=25,
               NORM_DRAIN=26, SCORE_DRAIN=27, NEXT_HEAD=28, BOUND=19, FFN_COPY=29, FFN_MAC=30;
    reg [4:0] state;
    reg [31:0] src_a, src_b, dst, params;
    reg [7:0] x_off, w_off, y_off, act_min, act_max;
    reg [31:0] multiplier;
    reg [4:0] shift;
    reg [7:0] rows;
    reg [11:0] depth, cols_left, stride;
    reg broadcast_a, gather, reuse_x, sum_v;
    // The descriptor omits the unused prefix of the square table.
    reg [7:0] first_square;
    wire [16:0] norm_offset = {3'd0,first_square,6'd0};
    reg compressed;
    reg [13:0] stream_words;
    // The CPU checks ID bounds and supplies one index per input token.
    // Each read fills a 512-byte row inside the current LayerNorm tile.
    reg [14:0] token [0:127];
    reg [6:0] token_row;
    wire [31:0] embedding = src_a + {8'd0,token[token_row],9'd0};

    reg matrix, normalize;
    // Layout 0 is ordinary row-major, 1..3 fold the V/Q/K transpose
    // into writeback, and 4 writes one P*V head into a 512-byte row.
    reg [2:0] layout;
    wire head_pair = layout == 2 || layout == 3;
    wire packed_fc = layout == 1 || head_pair;

    wire [4:0] chunk = rows >= 8 ? 5'd8 : rows[4:0];

    // Layout 5 packs a 512 -> 2048 FFN expansion into activation
    // RAM. Layout 6 consumes the packed columns in the next command.
    reg expanding, projecting;
    // Shorten the final projection write by draining the last 128
    // columns as four tiles while subsequent panels are still computing.
    wire tail = projecting && cols_left <= 128;
    wire [7:0] tile_cols = tail ? 8'd32 : cols_left >= 128 ? 8'd128 : cols_left[7:0];
    wire panel = state == FFN_MAC;
    // Keep the read channel on sparse weights between output tiles.
    reg panel_stream;
    always @(posedge clk) begin
        if (!rst_n || state == IDLE) panel_stream <= 0;
        else if (projecting && state == START_MAC) panel_stream <= 1;
    end
    wire panel_req, panel_done, panel_step, panel_first, panel_last;
    wire [31:0] panel_addr, panel_weight;
    wire [7:0] panel_len;
    reg [7:0] panel_len_q;
    wire [8:0] panel_word;
    wire [6:0] panel_col;
    wire insert, restore;
    wire [8:0] insert_word, restore_word;
    wire [6:0] restore_row;
    wire [3:0] insert_mask, ram_we;
    wire [11:0] ram_wr;
    wire [13:0] ram_rd;
    wire [31:0] ram_data, ram_out;

    // INCR bursts of up to 256 beats, always confined to a 4 KiB page.
    function [8:0] burst;
        input [31:0] address;
        input [16:0] words;
        reg [10:0] page;
        reg [8:0] limit;
        begin
            page = 11'd1024 - {1'b0,address[11:2]};
            limit = words >= 256 ? 9'd256 : words[8:0];
            burst = page < {2'b0,limit} ? page[8:0] : limit;
        end
    endfunction

    reg rd_go;
    reg [31:0] rd_base;
    reg [16:0] rd_words, rd_left, rd_index;
    // Track the final beat alongside the count. The decompressor
    // and RREADY logic can then test a single registered flag.
    reg rd_empty;
    // The fixed-ID AXI read channel returns bursts in order. Keep up
    // to four outstanding to cover the DDR latency at page boundaries.
    reg [16:0] unissued;
    reg [3:0] inflight;
    wire [8:0] rd_len = burst(M_AXI_ARADDR, unissued);
    assign M_AXI_ARLEN = panel_stream ? panel_len_q : rd_len[7:0] - 1'b1;
    wire read_beat = M_AXI_RREADY && M_AXI_RVALID;
    wire read_end = read_beat && rd_left == 1;
    wire read_req = M_AXI_ARVALID && M_AXI_ARREADY;
    wire read_rsp = read_beat && M_AXI_RLAST;
    wire panel_grant = panel_stream && panel_req && !M_AXI_ARVALID && inflight < 8;
    always @(posedge clk) begin
        if (!rst_n) begin
            M_AXI_ARVALID <= 0;
            rd_left <= 0;
            rd_empty <= 1;
            inflight <= 0;
            unissued <= 0;
        end else if (panel_stream) begin
            if (panel_grant) begin
                M_AXI_ARVALID <= 1;
                M_AXI_ARADDR <= panel_addr;
                panel_len_q <= panel_len;
            end else if (read_req) M_AXI_ARVALID <= 0;
            if (read_req != read_rsp)
                inflight <= read_req ? inflight + 1'b1 : inflight - 1'b1;
        end else if (rd_go) begin
            M_AXI_ARADDR <= rd_base;
            M_AXI_ARVALID <= 1;
            unissued <= rd_words;
            rd_left <= rd_words;
            rd_empty <= rd_words == 0;
            rd_index <= state == NORM_PARAMS ? norm_offset : 17'd0;
        end else begin
            if (read_req) begin
                M_AXI_ARVALID <= 0;
                M_AXI_ARADDR <= M_AXI_ARADDR + {21'd0,rd_len,2'b0};
                unissued <= unissued - {8'd0,rd_len};
            end else if (unissued != 0 && inflight < 4) M_AXI_ARVALID <= 1;
            if (read_req != read_rsp)
                inflight <= read_req ? inflight + 1'b1 : inflight - 1'b1;
            if (read_beat) begin
                rd_index <= rd_index + 1'b1;
                rd_left <= rd_left - 1'b1;
                rd_empty <= rd_left == 1;
            end
        end
    end

    // Stream four weights per accepted beat. Short BMM columns need
    // additional clocks so that all 128 rows drain before the next capture.
    // Compressed FCs use the same array, counters and rounding as raw
    // INT8. Advance the MAC on a decoded group instead of a DDR beat.
    wire score_ready, score_valid;
    wire zip_ready, zip_valid, zip_error;
    wire [31:0] zip_weight;
    wire decoding = compressed && state == MAC && !rd_go;
    NpuInflate inflate_i (
        .clk(clk), .active(decoding), .read(decoding && read_beat),
        .data(M_AXI_RDATA), .ended(rd_empty), .ready(zip_ready),
        .valid(zip_valid), .weights(zip_weight), .error(zip_error)
    );
    reg [8:0] k_word;
    reg [6:0] col;
    // Count from the column width to 128. The high bit alone tells
    // RREADY that the previous column has drained.
    reg [7:0] gap;
    assign M_AXI_RREADY = panel_stream || (!rd_empty) && (state != MAC || (compressed ? zip_ready : gap[7])) &&
                          (state != SCORES || score_ready);
    wire step = state == MAC && (compressed ? zip_valid : read_beat);
    wire first_k = k_word == 0;
    wire last_k = {1'b0,k_word} == depth[11:2] - 1'b1;
    wire last_col = {1'b0,col} == tile_cols - 1'b1;
    // Preload all projection biases before streaming weights. Other
    // layouts use the first 128 entries, one tile at a time.
    (* ram_style="block" *) reg [31:0] biases [0:511];
    reg [31:0] bias_q;
    reg have_bias;
    // V/Q/K each have four 128-column tiles. Map 512, 384, 256, 128 to 0..3.
    wire [1:0] head_tile = 2'd0 - cols_left[8:7];
    wire [1:0] bias_tile = tail ? 2'd3 : head_tile;
    reg [6:0] bank;
    reg [8:0] word_index;

    always @(posedge clk) begin
        if (state == START_MAC) begin
            k_word <= 0;
            col <= 0;
            gap <= 8'd128;
        end else if (state == SUM_V) begin
            col <= col + 1'b1;
        end else if (state == MAC) begin
            if (!gap[7]) gap <= gap + 1'b1;
            if (step) begin
                k_word <= last_k ? 0 : k_word + 1'b1;
                if (last_k) begin
                    col <= col + 1'b1;
                    if (depth < 512 && rows != 1)
                        gap <= {depth[8:2] == 0, depth[8:2]};
                end
            end
        end
    end

    // A compressed tile reserves its first 129 words for biases and
    // the payload length. Never allow a damaged length to leave the tile.
    wire payload_header = compressed && state == READ_BIAS && read_end;
    wire bad_length = M_AXI_RDATA < 14336 || M_AXI_RDATA > 16255;
    always @(posedge clk) begin
        if (state == START_X) begin
            bank <= 0;
            word_index <= 0;
        end else if (state == READ_X && read_beat) begin
            word_index <= word_index + 1'b1;
            if ({1'b0,word_index} == depth[11:2] - 1'b1) begin
                bank <= bank + 1'b1;
                word_index <= 0;
            end
        end
        if (payload_header) stream_words <= bad_length ? 14'd1 : M_AXI_RDATA[13:0];
        if (state == READ_BIAS && read_beat && !payload_header)
            biases[rd_index[8:0]] <= M_AXI_RDATA;
        // Match the array's weight input stage with a synchronous
        // bias read. Each panel selects the bias for its full column.
        bias_q <= biases[panel ? {bias_tile,panel_col} : {2'b0,col}];
        have_bias <= params != 0;
    end
    wire acc_valid, q_valid;
    wire single_row = rows == 1;
    wire [31:0] acc;
    wire [7:0] quantized;
    // Input offsets are negated signed bytes, hence the range -127..128.
    reg [6:0] out_row, out_col;
    NpuFfn ffn_i (
        .clk(clk), .rst_n(rst_n), .begin_first(expanding && state == START_X),
        .first_valid(expanding && q_valid), .single_row(single_row),
        .row(out_row), .value(quantized),
        .insert(insert), .insert_word(insert_word), .insert_mask(insert_mask),
        .copy(state == FFN_COPY), .copy_done(panel_done),
        .restore(restore), .restore_row(restore_row), .restore_word(restore_word),
        .start(projecting && state == START_MAC && !panel_stream),
        .stream(panel_stream), .running(panel),
        .weights(src_b), .req(panel_req), .grant(panel_grant),
        .address(panel_addr), .length(panel_len),
        .read(panel_stream && read_beat), .rdata(M_AXI_RDATA),
        .ram_we(ram_we), .ram_wr(ram_wr), .ram_data(ram_data),
        .ram_rd(ram_rd), .ram_out(ram_out),
        .step(panel_step), .first_k(panel_first), .last_k(panel_last),
        .k_word(panel_word), .col(panel_col), .weight(panel_weight)
    );
    // LayerNorm writes 125 contiguous rows of 128 words each. Mirror each
    // accepted beat into the idle GEMM banks while the residual copy goes
    // to DDR. Register WREADY and data before routing to the bank groups.
    reg norm_push;
    reg [31:0] norm_word;
    reg [13:0] norm_position;
    always @(posedge clk) begin
        norm_push <= rst_n && normalize && M_AXI_WVALID && M_AXI_WREADY;
        norm_word <= M_AXI_WDATA;
        if (state == NORM_START) norm_position <= 0;
        else if (norm_push) norm_position <= norm_position + 1'b1;
    end

    NpuArray array_i (
        .clk(clk), .rst_n(rst_n),
        .load((state == READ_X && read_beat) || insert || restore || norm_push),
        .load_row(insert ? out_row : restore ? restore_row :
                  norm_push ? norm_position[13:7] : bank),
        .load_word(insert ? insert_word : restore ? restore_word :
                   norm_push ? {2'd0,norm_position[6:0]} : word_index),
        .load_mask(insert ? insert_mask : 4'hf),
        .load_data(insert ? {4{quantized}} : restore ? ram_out :
                   norm_push ? norm_word : M_AXI_RDATA),
        .single_row(single_row), .step(step || panel_step),
        .first(panel ? panel_first : first_k), .last(panel ? panel_last : last_k),
        .k_word(panel ? panel_word : k_word),
        .weight(panel ? panel_weight : compressed ? zip_weight : M_AXI_RDATA),
        .bias(have_bias ? bias_q : 32'b0),
        .x_offset({x_off > 8'h80,x_off}), .w_offset({w_off > 8'h80,w_off}),
        .result_valid(acc_valid), .result(acc)
    );
    // Layout 1 drains all 128 rows. On the first padding row the running
    // sum still contains exactly the preceding 125 signed V values. Keep
    // writing the original V tensor to DDR for ordinary heads and retries.
    (* ram_style="distributed" *) reg signed [15:0] v_sums [0:511];
    reg signed [15:0] v_total;
    wire signed [15:0] v_byte = {{8{quantized[7]}},quantized};
    always @(posedge clk) begin
        if (q_valid && layout == 1) begin
            v_total <= out_row == 0 ? v_byte : v_total + v_byte;
            if (out_row == 125) v_sums[{head_tile,out_col}] <= v_total;
        end
    end

    // For a certified uniform probability row, each valid coefficient is
    // two and the three padding coefficients are zero. The centered sum
    // fits in 16 signed bits (125 * 255), before the final doubling.
    wire signed [15:0] v_offset = {{8{w_off > 8'h80}},w_off};
    reg signed [15:0] v_correction, v_centered;
    reg v_valid;
    always @(posedge clk) begin
        v_correction <= (v_offset << 7) - (v_offset << 1) - v_offset;
        v_centered <= v_sums[{head_tile,col}] + v_correction;
        v_valid <= rst_n && state == SUM_V;
    end
    wire [31:0] v_acc = {{15{v_centered[15]}},v_centered,1'b0};
    NpuRequant quantizer (
        .clk(clk), .rst_n(rst_n), .valid(acc_valid || v_valid),
        .acc(v_valid ? v_acc : acc),
        .multiplier(multiplier), .shift(shift), .offset(y_off),
        .lo(act_min), .hi(act_max), .out_valid(q_valid), .value(quantized)
    );

    // Each operand BRAM has two eight-row banks. During a round the
    // DMA fills one bank and the pipeline consumes the other. The
    // previous result drains from a separate output bank.
    reg fill_bank, norm_bank, norm_active, norm_ready, norm_go;
    reg [4:0] norm_rows;
    // Carry the two rows still in the normalization pipeline into the
    // next eight-row bank. Only the last bank needs two drain rounds.
    reg norm_first, norm_final;
    reg [4:0] completed_rows;
    wire [13:0] calc_bytes = {completed_rows,9'd0};
    wire gather_load = gather && state == A_READ;
    wire [14:0] norm_index = state == NORM_PARAMS ? rd_index[14:0] :
                            gather_load ?
                            {4'd0,token_row[3:0],rd_index[6:0]} :
                            {4'd0,fill_bank,rd_index[9:0]};
    wire norm_valid;
    wire [15:0] norm_value;
    reg [12:0] norm_count;
    NpuNorm norm_i (
        .use_ffn(expanding || projecting), .ffn_we(ram_we),
        .ffn_wr(ram_wr), .ffn_data(ram_data), .ffn_rd(ram_rd), .ffn_out(ram_out),
        .clk(clk), .rst_n(rst_n),
        .param_load(state == NORM_PARAMS && read_beat),
        .a_load(state == A_READ && read_beat), .b_load(state == B_READ && read_beat),
        .index(norm_index), .data(M_AXI_RDATA),
        .start(norm_go), .rows(norm_rows), .broadcast_a(broadcast_a),
        .bank(norm_bank), .first_bank(norm_first), .last_bank(norm_final),
        .valid(norm_valid), .value(norm_value)
    );
    always @(posedge clk) begin
        if (norm_go || state == NORM_START) begin
            norm_count <= 0;
            norm_ready <= 0;
        end else if (norm_valid) begin
            norm_count <= norm_count + 13'd2;
            if ({1'b0,norm_count} == calc_bytes-14'd2) norm_ready <= 1;
        end
    end

    wire [31:0] score_value;
    reg [13:0] score_count;
    reg [7:0] score_skip;
    reg repeat_pv, test_qk;
    reg signed [7:0] score_min, score_max;
    reg tied_qk;
    NpuScores scores_i (
        .clk(clk), .rst_n(rst_n), .load(state == MAP_READ && read_beat),
        .index(rd_index[6:0]), .data(M_AXI_RDATA),
        .read(state == SCORES && read_beat), .ready(score_ready),
        .valid(score_valid), .value(score_value)
    );
    always @(posedge clk) begin
        if (state == SCORES_START) score_count <= 0;
        else if (score_valid) score_count <= score_count + 14'd4;
    end

    // Transpose the column stream into a tile of up to 128 x 128 bytes.
    reg [11:0] row_base;
    wire bound_done;
    wire [7:0] bound_mask;
    NpuBound bounds_i (
        .clk(clk), .rst_n(rst_n), .valid(q_valid && head_pair),
        .key(layout == 3), .head({head_tile,out_col[6]}),
        .row(out_row), .col(out_col[5:0]), .value(quantized), .zero(y_off),
        .start(state == IDLE && NPU_start && funct7_i[6:0] == 16),
        .limit({rs2_i[11:0],rs1_i}), .done(bound_done), .mask(bound_mask)
    );
    // Each 128-column FC tile contains two heads. V is written with
    // tokens contiguous, Q and K with the 64 channels contiguous.
    // A rejected norm bound can still have uniform attention scores.
    // Track the exact constant MUL interval supplied by software while
    // quantizing the tile. Ignore the padded rows and columns.
    always @(posedge clk) begin
        if (state == START_MAC) tied_qk <= test_qk;
        else if (q_valid && out_row < 125 && out_col < 125 &&
                 ($signed(quantized) < score_min || $signed(quantized) > score_max))
            tied_qk <= 0;
    end
    wire [11:0] head_offset = layout == 2 ? 12'd2000 : 12'd2048;
    wire [11:0] pair_addr = {1'b0,out_row,out_col[5:2]} +
                            (out_col[6] ? head_offset : 12'd0);
    wire [11:0] tile_addr = layout == 1 ? {out_col,out_row[6:2]} :
                            head_pair ? pair_addr : row_base + {7'b0,out_col[6:2]};
    wire [11:0] put_addr = score_valid ? score_count[13:2] :
                            norm_valid ? {1'b0,norm_count[12:2]} : tile_addr;
    wire [1:0] byte_sel = layout == 1 ? out_row[1:0] : out_col[1:0];
    wire [7:0] byte_in = {1'b0,out_row} >= rows ? 8'd0 : quantized;
    wire [31:0] put_word = score_valid ? score_value :
                           norm_valid ? {2{norm_value}} : {4{byte_in}};
    wire write_lane = {1'b0,out_row} < rows || layout == 1 || layout == 3;
    wire [3:0] enables = score_valid ? 4'hf :
                         norm_valid ? (norm_count[1] ? 4'hc : 4'h3) :
                         (q_valid && write_lane) ? (4'b1 << byte_sel) : 4'b0;
    always @(posedge clk) begin
        if (state == START_MAC) begin
            out_row <= 0;
            out_col <= 0;
            row_base <= 0;
        end else if (q_valid) begin
            out_row <= out_row + 1'b1;
            row_base <= row_base + {6'b0,tile_cols[7:2]};
            if (single_row || &out_row) begin
                out_row <= 0;
                row_base <= 0;
                out_col <= out_col + 1'b1;
            end
        end
    end

    // Keep AW and W independent. Only advance the BRAM address when the
    // output register can accept a word, including across WREADY stalls.
    // Alternate output banks so that the next matrix tile can run while
    // the previous result drains. A stalled B response holds the bank.
    reg write_go, wr_busy, put_bank;
    wire [12:0] put_index = {put_bank,put_addr};
    reg [7:0] wr_rows;
    reg [12:0] row_words, wr_left;
    reg [31:0] row_addr;
    reg [12:0] rd_addr;
    reg [8:0] beats;
    wire [8:0] wr_len = burst(M_AXI_AWADDR, {4'b0,wr_left});
    assign M_AXI_AWLEN = wr_len[7:0] - 1'b1;
    wire fetch_word = beats != 0 && (!M_AXI_WVALID || M_AXI_WREADY);
    // The interconnect preserves response order for the fixed AXI ID.
    // Count a burst when its address and first beat become eligible.
    // Keep the tile bank busy until the final response, even on errors.
    reg [2:0] outstanding;
    reg last_issued;
    wire wr_done = M_AXI_BVALID && last_issued && outstanding == 1;
    (* ram_style="block" *) reg [31:0] tile [0:8191];
    always @(posedge clk) begin
        if (enables[0]) tile[put_index][7:0]   <= put_word[7:0];
        if (enables[1]) tile[put_index][15:8]  <= put_word[15:8];
        if (enables[2]) tile[put_index][23:16] <= put_word[23:16];
        if (enables[3]) tile[put_index][31:24] <= put_word[31:24];
        if (fetch_word) M_AXI_WDATA <= tile[rd_addr];
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            wr_busy <= 0;
            put_bank <= 0;
        end else if (write_go) begin
            wr_busy <= 1;
            put_bank <= !put_bank;
        end else if (wr_done) wr_busy <= 0;
    end

    reg issue;
    always @(posedge clk) begin
        if (!rst_n) begin
            outstanding <= 0;
            last_issued <= 0;
        end else begin
            if (issue != M_AXI_BVALID)
                outstanding <= issue ? outstanding + 1'b1 : outstanding - 1'b1;
            if (write_go) last_issued <= 0;
            else if (issue) last_issued <= wr_left == {4'b0,wr_len} && wr_rows == 1;
        end
    end
    // A stalled last beat is already safe in WDATA. The next burst can
    // issue once AW has handshaken, without waiting for the B channel.
    wire buffered = beats == 0 || (fetch_word && beats == 1);
    wire advance_write = wr_busy && !issue && !last_issued && !M_AXI_AWVALID &&
                         buffered && outstanding < 4;
    always @(posedge clk) begin
        if (!rst_n) begin
            M_AXI_AWVALID <= 0;
            M_AXI_WVALID <= 0;
            M_AXI_WLAST <= 0;
            issue <= 0;
            beats <= 0;
        end else if (write_go) begin
            row_addr <= dst;
            M_AXI_AWADDR <= dst;
            wr_left <= row_words;
            wr_rows <= (matrix && !packed_fc) ?
                       (repeat_pv ? 8'd125 : rows) : 8'd1;
            rd_addr <= {put_bank,12'b0};
            issue <= 1;
        end else begin
            if (issue) begin
                issue <= 0;
                M_AXI_AWVALID <= 1;
                beats <= wr_len;
            end else if (M_AXI_AWREADY) M_AXI_AWVALID <= 0;
            if (fetch_word) begin
                M_AXI_WVALID <= 1;
                M_AXI_WLAST <= beats == 1;
                beats <= beats - 1'b1;
                rd_addr <= rd_addr + 1'b1;
            end else if (M_AXI_WREADY) begin
                M_AXI_WVALID <= 0;
                M_AXI_WLAST <= 0;
            end
            if (advance_write) begin
                issue <= 1;
                if (wr_left != {4'b0,wr_len}) begin
                    M_AXI_AWADDR <= M_AXI_AWADDR + {21'b0,wr_len,2'b0};
                    wr_left <= wr_left - {4'b0,wr_len};
                end else begin
                    row_addr <= row_addr + {20'b0,stride};
                    M_AXI_AWADDR <= row_addr + {20'b0,stride};
                    wr_left <= row_words;
                    wr_rows <= wr_rows - 1'b1;
                    // A certified head uses the same one-row P*V result
                    // for every token. Replay that row at the normal stride.
                    if (repeat_pv) rd_addr <= {!put_bank,12'd0};
                end
            end
        end
    end

    reg bus_error;
    always @(posedge clk) begin
        if (state == IDLE) bus_error <= 0;
        else if ((payload_header && bad_length) || (decoding && zip_error) ||
                 (read_beat && M_AXI_RRESP != 0) ||
                 (M_AXI_BVALID && M_AXI_BRESP != 0)) bus_error <= 1;
    end

    // The read length is used after TILE. Keep the short final
    // dense tile independent of the projection's writeback schedule.
    wire [7:0] dense_cols = cols_left >= 128 ? 8'd128 : cols_left[7:0];
    reg [16:0] weights_words;
    always @(posedge clk) weights_words <= dense_cols * depth[11:2];
    wire [13:0] norm_bytes = {chunk,9'd0};
    always @(posedge clk) begin
        rd_go <= 0;
        write_go <= 0;
        NPU_done <= 0;
        norm_go <= 0;
        if (write_go && normalize) dst <= dst + {17'd0,row_words,2'b0};
        if (!rst_n) begin
            state <= IDLE;
            NPU_out <= 0;
        end else case (state)
            IDLE: if (NPU_start) begin
                NPU_out <= 0;
                NPU_done <= 1;
                matrix <= funct7_i[3:0] == 12;
                normalize <= funct7_i[3:0] == 13;
                expanding <= funct7_i[3:0] == 12 && layout == 5;
                projecting <= funct7_i[3:0] == 12 && layout == 6;
                case (funct7_i[6:0])
                    8: begin src_a <= rs1_i; src_b <= rs2_i; end
                    9: begin dst <= rs1_i; params <= rs2_i; end
                    10: begin
                        {y_off,w_off,x_off} <= rs1_i[23:0];
                        multiplier <= rs2_i;
                    end
                    11: begin
                        {act_max,act_min} <= rs1_i[23:8];
                        shift <= rs1_i[4:0];
                        layout <= rs2_i[2:0];
                    end
                    12: begin
                        compressed <= rs1_i[24];
                        rows <= rs1_i[23:16];
                        depth <= rs1_i[11:0];
                        cols_left <= rs2_i[11:0];
                        repeat_pv <= rs2_i[12] && layout == 4;
                        test_qk <= rs2_i[13] && layout == 0;
                        reuse_x <= rs2_i[14];
                        sum_v <= rs2_i[15] && layout == 0 &&
                                 rs1_i[24:0] == 25'h0010080 && rs2_i[11:0] == 512;
                        score_min <= rs2_i[23:16];
                        score_max <= rs2_i[31:24];
                        stride <= layout == 4 ? 12'd512 : rs2_i[11:0];
                        NPU_done <= 0;
                        state <= layout == 6 ? FFN_COPY : START_X;
                    end
                    13: begin
                        broadcast_a <= rs1_i[0];
                        gather <= rs1_i[1];
                        first_square <= rs2_i[7:0];
                        token_row <= 0;
                        rows <= 125;
                        NPU_done <= 0;
                        state <= NORM_START;
                    end
                    14: token[rs1_i[6:0]] <= rs2_i[14:0];
                    15: begin
                        score_skip <= rs1_i[7:0];
                        if (!(&rs1_i[7:0])) begin
                            NPU_done <= 0;
                            state <= MAP_START;
                        end
                    end
                    16: begin
                        NPU_done <= 0;
                        state <= BOUND;
                    end
                    default: if (funct3_i[2:0] == 0)
                        NPU_out <= rs1_i + rs2_i + funct7_i;
                endcase
            end
            BOUND: if (bound_done) begin
                NPU_out <= {24'd0,bound_mask};
                NPU_done <= 1;
                state <= IDLE;
            end
            FFN_COPY: if (panel_done && !restore) state <= TILE;
            // Keep START_X even for a resident input: it resets FFN packing.
            START_X: if (sum_v) state <= START_MAC;
            else if (reuse_x) state <= TILE;
            else begin
                rd_go <= 1;
                rd_base <= src_a;
                rd_words <= rows * depth[11:2];
                state <= READ_X;
            end
            READ_X: if (read_end) state <= TILE;
            TILE: begin
                if (compressed || params != 0) begin
                    rd_go <= 1;
                    rd_base <= compressed ? src_b : params;
                    rd_words <= projecting ? 17'd512 : compressed ? 17'd129 : {9'b0,tile_cols};
                    state <= READ_BIAS;
                end else state <= START_MAC;
            end
            READ_BIAS: if (read_end) state <= START_MAC;
            FFN_MAC: if (panel_step && panel_last &&
                         (&panel_col || (tail && &panel_col[4:0]))) state <= DRAIN;
            SUM_V: if (last_col) state <= DRAIN;
            START_MAC: if (sum_v) state <= SUM_V;
            else if (projecting) state <= FFN_MAC;
            else begin
                rd_go <= 1;
                rd_base <= compressed ? src_b + 516 : src_b;
                rd_words <= compressed ? {3'd0,stream_words} : weights_words;
                state <= MAC;
            end
            MAC: if (step && last_k && last_col) state <= DRAIN;
            DRAIN: if (q_valid && (single_row || &out_row) && {1'b0,out_col} == tile_cols-1'b1)
                state <= WAIT_TILE;
            // A corrupted stream may end early. Drain every remaining
            // read response before starting another read or returning.
            WAIT_TILE: if (!rd_empty) state <= WAIT_TILE;
            else if (expanding) begin
                state <= cols_left > 128 ? NEXT_TILE : FINISH;
            end else if (!wr_busy) begin
                if (tied_qk) begin
                    // No consumer will read the 16 KB score tile. Return
                    // the uniform flag only if the AXI reads succeeded.
                    NPU_out <= {30'd0,!bus_error,bus_error};
                    NPU_done <= 1;
                    state <= IDLE;
                end else begin
                    write_go <= 1;
                    row_words <= packed_fc ? (layout == 2 ? 13'd4000 : 13'd4096)
                                           : {7'b0,tile_cols[7:2]};
                    state <= cols_left > {4'b0,tile_cols} ? NEXT_TILE : STORE;
                end
            end
            NEXT_TILE: begin
                cols_left <= cols_left - (tail ? 12'd32 : 12'd128);
                dst <= dst + (packed_fc ? (layout == 2 ? 16000 : 16384) : tail ? 32 : 128);
                // Only a full 128-column dense tile has a successor.
                // The FFN panel engine keeps a fixed base address.
                if (!projecting) src_b <= src_b + {13'b0,depth[11:2],9'b0};
                if (params != 0) params <= params + 512;
                state <= (projecting || sum_v) ? START_MAC : TILE;
            end
            NORM_START: begin
                norm_active <= 0;
                fill_bank <= 0;
                rd_go <= 1;
                rd_base <= params;
                rd_words <= 17'd22408 - norm_offset;
                state <= NORM_PARAMS;
            end
            NORM_PARAMS: if (read_end) state <= A_START;
            A_START: begin
                rd_go <= 1;
                rd_base <= gather ? embedding : src_a;
                rd_words <= (broadcast_a || gather) ? 17'd128 : {5'b0,norm_bytes[13:2]};
                state <= A_READ;
            end
            A_READ: if (read_end) begin
                if (gather) token_row <= token_row + 1'b1;
                state <= !gather || &token_row[2:0] || token_row == 124 ?
                         B_START : A_START;
            end
            B_START: begin
                rd_go <= 1;
                rd_base <= src_b;
                rd_words <= {5'b0,norm_bytes[13:2]};
                state <= B_READ;
            end
            B_READ: if (read_end) state <= NORM;
            NORM: if (!norm_active || (norm_ready && !wr_busy)) begin
                if (norm_active) begin
                    write_go <= 1;
                    row_words <= {1'b0,calc_bytes[13:2]};
                end
                norm_active <= 1;
                norm_go <= 1;
                norm_rows <= chunk;
                norm_first <= !norm_active;
                norm_final <= rows <= 8;
                completed_rows <= !norm_active ? 5'd6 :
                                  rows <= 8 ? chunk + 5'd2 : 5'd8;
                norm_bank <= fill_bank;
                fill_bank <= !fill_bank;
                if (rows > 8) begin
                    rows <= rows - 8;
                    if (!gather) src_a <= src_a + 4096;
                    src_b <= src_b + 4096;
                    state <= broadcast_a ? B_START : A_START;
                end else state <= NORM_DRAIN;
            end
            NORM_DRAIN: if (norm_ready && !wr_busy && !norm_go) begin
                write_go <= 1;
                row_words <= {1'b0,calc_bytes[13:2]};
                state <= STORE;
            end
            MAP_START: begin
                rd_go <= 1;
                rd_base <= src_b;
                rd_words <= 96;
                state <= MAP_READ;
            end
            MAP_READ: if (read_end) state <= SCORES_START;
            SCORES_START: if (score_skip[0]) begin
                state <= NEXT_HEAD;
            end else begin
                rd_go <= 1;
                rd_base <= src_a;
                rd_words <= 4000;
                state <= SCORES;
            end
            SCORES: if (score_valid && score_count == 15996) state <= SCORE_DRAIN;
            SCORE_DRAIN: if (!wr_busy) begin
                write_go <= 1;
                row_words <= 4000;
                state <= &score_skip[7:1] ? STORE : NEXT_HEAD;
            end
            NEXT_HEAD: begin
                score_skip <= {1'b1,score_skip[7:1]};
                src_a <= src_a + 16000;
                dst <= dst + 16000;
                state <= SCORES_START;
            end
            STORE: if (wr_done) state <= FINISH;
            FINISH: begin
                NPU_out <= {31'b0,bus_error};
                NPU_done <= 1;
                state <= IDLE;
            end
            default: state <= IDLE;
        endcase
    end
endmodule
