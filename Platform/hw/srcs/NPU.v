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
               B_START=14, B_READ=15, NORM=16, MAP_START=20, MAP_READ=21,
               SCORES_START=22, SCORES=23, WAIT_TILE=24, NEXT_TILE=25,
               NORM_DRAIN=26, SCORE_DRAIN=27, NEXT_HEAD=28, BOUND=19, FFN_COPY=29, FFN_MAC=30;
    reg [4:0] state;
    reg [31:0] src_a, src_b, dst, params;
    reg [7:0] x_off, w_off, y_off, act_min, act_max;
    reg [31:0] multiplier;
    reg [4:0] shift;
    reg [7:0] rows;
    reg [11:0] depth, cols_left, stride;
    reg broadcast_a, gather;
    // The CPU checks ID bounds and supplies one index per input token.
    // Each read fills a 512-byte row inside the current LayerNorm tile.
    reg [14:0] token [0:127];
    reg [6:0] token_row;
    wire [31:0] embedding = src_a + {8'd0,token[token_row],9'd0};

    reg [3:0] op;
    // Layout 0 is ordinary row-major, 1..3 fold the V/Q/K transpose
    // into writeback, and 4 writes one P*V head into a 512-byte row.
    reg [2:0] layout;
    wire head_pair = layout == 2 || layout == 3;
    wire packed_fc = layout == 1 || head_pair;
    wire [7:0] tile_cols = cols_left >= 128 ? 8'd128 : cols_left[7:0];
    wire [4:0] chunk = rows >= 8 ? 5'd8 : rows[4:0];

    // Layout 5 packs a 512 -> 2048 FFN expansion into activation
    // RAM. Layout 6 consumes the packed columns in the next command.
    wire expanding = layout == 5 && op == 12;
    wire projecting = layout == 6 && op == 12;
    wire panel = state == FFN_MAC;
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
    // The fixed-ID AXI read channel returns bursts in order. Keep up
    // to four outstanding to cover the DDR latency at page boundaries.
    reg [16:0] unissued;
    reg [2:0] inflight;
    wire [8:0] rd_len = burst(M_AXI_ARADDR, unissued);
    assign M_AXI_ARLEN = panel ? panel_len_q : rd_len[7:0] - 1'b1;
    wire read_beat = M_AXI_RREADY && M_AXI_RVALID;
    wire read_end = read_beat && rd_left == 1;
    wire read_req = M_AXI_ARVALID && M_AXI_ARREADY;
    wire read_rsp = read_beat && M_AXI_RLAST;
    wire panel_grant = panel && panel_req && !M_AXI_ARVALID && inflight < 6;
    always @(posedge clk) begin
        if (!rst_n) begin
            M_AXI_ARVALID <= 0;
            rd_left <= 0;
            inflight <= 0;
            unissued <= 0;
        end else if (panel) begin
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
            rd_index <= 0;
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
            end
        end
    end

    // Stream four weights per accepted beat. Short BMM columns need
    // additional clocks so that all 128 rows drain before the next capture.
    wire score_ready, score_valid;
    reg [8:0] k_word;
    reg [6:0] col, gap;
    assign M_AXI_RREADY = panel || (rd_left != 0) && (state != MAC || gap == 0) &&
                          (state != SCORES || score_ready);
    wire step = state == MAC && read_beat;
    wire first_k = k_word == 0;
    wire last_k = {1'b0,k_word} == depth[11:2] - 1'b1;
    wire last_col = {1'b0,col} == tile_cols - 1'b1;
    reg [31:0] biases [0:127];
    reg [6:0] bank;
    reg [8:0] word_index;

    always @(posedge clk) begin
        if (state == START_MAC) begin
            k_word <= 0;
            col <= 0;
            gap <= 0;
        end else if (state == MAC) begin
            if (gap != 0) gap <= gap - 1'b1;
            if (step) begin
                k_word <= last_k ? 0 : k_word + 1'b1;
                if (last_k) begin
                    col <= col + 1'b1;
                    if (depth < 512 && rows != 1) gap <= 7'd0 - depth[8:2];
                end
            end
        end
    end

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
        if (state == READ_BIAS && read_beat) biases[rd_index[6:0]] <= M_AXI_RDATA;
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
        .start(projecting && state == START_MAC), .running(panel),
        .weights(src_b), .req(panel_req), .grant(panel_grant),
        .address(panel_addr), .length(panel_len),
        .read(panel && read_beat), .rdata(M_AXI_RDATA),
        .ram_we(ram_we), .ram_wr(ram_wr), .ram_data(ram_data),
        .ram_rd(ram_rd), .ram_out(ram_out),
        .step(panel_step), .first_k(panel_first), .last_k(panel_last),
        .k_word(panel_word), .col(panel_col), .weight(panel_weight)
    );
    NpuArray array_i (
        .clk(clk), .rst_n(rst_n),
        .load((state == READ_X && read_beat) || insert || restore),
        .load_row(insert ? out_row : restore ? restore_row : bank),
        .load_word(insert ? insert_word : restore ? restore_word : word_index),
        .load_mask(insert ? insert_mask : 4'hf),
        .load_data(insert ? {4{quantized}} : restore ? ram_out : M_AXI_RDATA),
        .single_row(single_row), .step(step || panel_step),
        .first(panel ? panel_first : first_k), .last(panel ? panel_last : last_k),
        .k_word(panel ? panel_word : k_word),
        .weight(panel ? panel_weight : M_AXI_RDATA),
        .bias(params == 0 ? 32'b0 : biases[panel ? panel_col : col]),
        .x_offset({x_off > 8'h80,x_off}), .w_offset({w_off > 8'h80,w_off}),
        .result_valid(acc_valid), .result(acc)
    );
    NpuRequant quantizer (
        .clk(clk), .rst_n(rst_n), .valid(acc_valid), .acc(acc),
        .multiplier(multiplier), .shift(shift), .offset(y_off),
        .lo(act_min), .hi(act_max), .out_valid(q_valid), .value(quantized)
    );

    // Each operand BRAM has two eight-row banks. During a round the
    // DMA fills one bank and the pipeline consumes the other. The
    // previous result drains from a separate output bank.
    reg fill_bank, norm_bank, norm_active, norm_ready, norm_go;
    reg [4:0] norm_rows;
    wire [13:0] calc_bytes = {norm_rows,9'd0};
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
        .bank(norm_bank),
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
    // Q/K are 512 columns in four two-head tiles. Count down 512,
    // 384, 256, 128 and convert the low two tile bits to 0..3.
    wire [1:0] head_tile = 2'd0 - cols_left[8:7];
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
    wire wr_done = M_AXI_BVALID && wr_left == {4'b0,wr_len} && wr_rows == 1;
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
            M_AXI_AWVALID <= 0;
            M_AXI_WVALID <= 0;
            M_AXI_WLAST <= 0;
            issue <= 0;
            beats <= 0;
        end else if (write_go) begin
            row_addr <= dst;
            M_AXI_AWADDR <= dst;
            wr_left <= row_words;
            wr_rows <= (op == 12 && !packed_fc) ?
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
            if (M_AXI_BVALID && !wr_done) begin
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
        else if ((read_beat && M_AXI_RRESP != 0) ||
                 (M_AXI_BVALID && M_AXI_BRESP != 0)) bus_error <= 1;
    end

    wire [16:0] weights_words = tile_cols * depth[11:2];
    wire [13:0] norm_bytes = {chunk,9'd0};
    always @(posedge clk) begin
        rd_go <= 0;
        write_go <= 0;
        NPU_done <= 0;
        norm_go <= 0;
        if (write_go && op == 13) dst <= dst + 4096;
        if (!rst_n) begin
            state <= IDLE;
            NPU_out <= 0;
        end else case (state)
            IDLE: if (NPU_start) begin
                NPU_out <= 0;
                NPU_done <= 1;
                op <= funct7_i[3:0];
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
                        rows <= rs1_i[23:16];
                        depth <= rs1_i[11:0];
                        cols_left <= rs2_i[11:0];
                        repeat_pv <= rs2_i[12] && layout == 4;
                        test_qk <= rs2_i[13] && layout == 0;
                        score_min <= rs2_i[23:16];
                        score_max <= rs2_i[31:24];
                        stride <= layout == 4 ? 12'd512 : rs2_i[11:0];
                        NPU_done <= 0;
                        state <= layout == 6 ? FFN_COPY : START_X;
                    end
                    13: begin
                        broadcast_a <= rs1_i[0];
                        gather <= rs1_i[1];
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
            START_X: begin
                rd_go <= 1;
                rd_base <= src_a;
                rd_words <= rows * depth[11:2];
                state <= READ_X;
            end
            READ_X: if (read_end) state <= TILE;
            TILE: begin
                if (params != 0) begin
                    rd_go <= 1;
                    rd_base <= params;
                    rd_words <= {9'b0,tile_cols};
                    state <= READ_BIAS;
                end else state <= START_MAC;
            end
            READ_BIAS: if (read_end) state <= START_MAC;
            FFN_MAC: if (panel_step && panel_last && &panel_col) state <= DRAIN;
            START_MAC: if (projecting) state <= FFN_MAC;
            else begin
                rd_go <= 1;
                rd_base <= src_b;
                rd_words <= weights_words;
                state <= MAC;
            end
            MAC: if (step && last_k && last_col) state <= DRAIN;
            DRAIN: if (q_valid && (single_row || &out_row) && {1'b0,out_col} == tile_cols-1'b1)
                state <= WAIT_TILE;
            WAIT_TILE: if (expanding) begin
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
                    state <= cols_left > 128 ? NEXT_TILE : STORE;
                end
            end
            NEXT_TILE: begin
                cols_left <= cols_left - 128;
                dst <= dst + (packed_fc ? (layout == 2 ? 16000 : 16384) : 128);
                src_b <= src_b + {13'b0,weights_words,2'b0};
                if (params != 0) params <= params + 512;
                state <= TILE;
            end
            NORM_START: begin
                norm_active <= 0;
                fill_bank <= 0;
                rd_go <= 1;
                rd_base <= params;
                rd_words <= 24392;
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
