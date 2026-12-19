`timescale 1ns / 1ps

// Blocking CUSTOM-0 accelerator. Commands 8-11 configure operands,
// 12 runs matrix multiplication, 13 applies a LUT, 14 reduces rows,
// and 15 maps padded attention scores and applies quantized softmax.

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
               LUT_START=10, LUT_READ=11, A_START=12, A_READ=13,
               B_START=14, B_READ=15, VECTOR=16, VECTOR_END=17,
               SUM_START=18, SUM_READ=19, MAP_START=20, MAP_READ=21,
               SCORES_START=22, SCORES=23;
    reg [4:0] state;
    reg [31:0] src_a, src_b, dst, params;
    reg [7:0] x_off, w_off, y_off, act_min, act_max;
    reg [31:0] multiplier;
    reg [4:0] shift;
    reg [7:0] rows;
    reg [11:0] depth, cols_left, stride;
    reg [1:0] mode;
    reg [3:0] op;
    // Layout 0 is ordinary row-major, 1..3 fold the V/Q/K transpose
    // into writeback, and 4 writes one P*V head into a 512-byte row.
    reg [2:0] layout;
    wire head_pair = layout == 2 || layout == 3;
    wire packed_fc = layout == 1 || head_pair;
    wire [7:0] tile_cols = cols_left >= 128 ? 8'd128 : cols_left[7:0];
    wire [4:0] chunk = rows >= 16 ? 5'd16 : rows[4:0];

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
    wire [8:0] rd_len = burst(M_AXI_ARADDR, rd_left);
    assign M_AXI_ARLEN = rd_len[7:0] - 1'b1;
    wire read_beat = M_AXI_RREADY && M_AXI_RVALID;
    wire read_end = read_beat && rd_left == 1;
    reg [31:0] rd_next;
    always @(posedge clk) begin
        if (!rst_n) begin
            M_AXI_ARVALID <= 0;
            rd_left <= 0;
        end else if (rd_go) begin
            M_AXI_ARADDR <= rd_base;
            M_AXI_ARVALID <= 1;
            rd_left <= rd_words;
            rd_index <= 0;
        end else begin
            if (M_AXI_ARVALID && M_AXI_ARREADY) begin
                M_AXI_ARVALID <= 0;
                rd_next <= M_AXI_ARADDR + {21'd0,rd_len,2'b0};
            end
            if (read_beat) begin
                rd_index <= rd_index + 1'b1;
                rd_left <= rd_left - 1'b1;
                if (M_AXI_RLAST && rd_left != 1) begin
                    M_AXI_ARVALID <= 1;
                    M_AXI_ARADDR <= rd_next;
                end
            end
        end
    end

    // Buffer incoming weights so DDR bursts and the two-byte MAC stream
    // can stall independently. K and the column count are multiples of four.
    (* ram_style="distributed" *) reg [31:0] fifo [0:127];
    reg [7:0] head, tail;
    wire full = head == {~tail[7],tail[6:0]};
    wire score_ready, score_valid;
    assign M_AXI_RREADY = (rd_left != 0) && (state != MAC || !full) &&
                          (state != SCORES || score_ready);
    reg [8:0] k_word;
    reg first_k;
    reg [1:0] pending;
    // Each bit covers two channels. If both halves are empty, issue the
    // upper half as a zero pair. Even then 2048 / 4 >= 128 drain clocks.
    wire upper = !pending[0];
    wire pop_word = !(&pending);
    reg [6:0] col;
    reg [6:0] gap;
    wire step = state == MAC && head != tail && gap == 0;
    wire [31:0] weight_word = fifo[head[6:0]];
    wire [15:0] weight = upper ? weight_word[31:16] : weight_word[15:0];
    wire last_k = pop_word && {1'b0,k_word} == depth[11:2] - 1'b1;
    wire last_col = {1'b0,col} == tile_cols - 1'b1;
    reg [31:0] biases [0:127];
    reg [6:0] bank;
    reg [8:0] word_index;

    // FFN activation channels may equal the zero point in every row.
    // Rebuild the mask per invocation from the actual input. Register each
    // update so neither the AXI data nor the mask RAM is on the MAC path.
    (* ram_style="distributed" *) reg [1:0] active [0:511];
    reg [7:0] zero_point;
    reg [1:0] nonzero;
    reg [8:0] update_word;
    reg update_mask, new_row_set;
    wire sparse = depth == 2048;
    wire [8:0] mask_addr = update_mask ? update_word :
                           state == START_MAC ? 0 : k_word + 9'd1;
    wire [1:0] next_mask = sparse ? active[mask_addr] : 2'b11;
    always @(posedge clk) begin
        if (state == START_X) zero_point <= 8'd0 - x_off;
        update_mask <= rst_n && sparse && state == READ_X && read_beat;
        update_word <= word_index;
        new_row_set <= bank == 0;
        nonzero <= {M_AXI_RDATA[31:16] != {2{zero_point}},
                    M_AXI_RDATA[15:0]  != {2{zero_point}}};
        if (update_mask)
            active[mask_addr] <= new_row_set ? nonzero : nonzero | active[mask_addr];
    end

    always @(posedge clk) begin
        if (state == START_MAC) begin
            head <= 0;
            tail <= 0;
            k_word <= 0;
            first_k <= 1;
            pending <= next_mask;
            col <= 0;
            gap <= 0;
        end else if (state == MAC) begin
            if (read_beat) begin
                fifo[tail[6:0]] <= M_AXI_RDATA;
                tail <= tail + 1'b1;
            end
            if (gap != 0) gap <= gap - 1'b1;
            if (step) begin
                first_k <= last_k;
                pending <= pop_word ? next_mask : 2'b10;
                if (pop_word) begin
                    head <= head + 1'b1;
                    k_word <= last_k ? 0 : k_word + 1'b1;
                end
                if (last_k) begin
                    col <= col + 1'b1;
                    // Always reserve 128 clocks to serialize a column.
                    if (depth < 256) gap <= 7'd0 - depth[7:1];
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
    wire [31:0] acc;
    wire [7:0] quantized;
    // Input offsets are negated signed bytes, hence the range -127..128.
    NpuArray array_i (
        .clk(clk), .rst_n(rst_n), .load(state == READ_X && read_beat),
        .load_row(bank), .load_word(word_index), .load_data(M_AXI_RDATA),
        .step(step), .first(first_k), .last(last_k),
        .k_word(k_word), .upper(upper), .weight(weight),
        .bias(params == 0 ? 32'b0 : biases[col]),
        .x_offset({x_off > 8'h80,x_off}), .w_offset({w_off > 8'h80,w_off}),
        .result_valid(acc_valid), .result(acc)
    );
    NpuRequant quantizer (
        .clk(clk), .rst_n(rst_n), .valid(acc_valid), .acc(acc),
        .multiplier(multiplier), .shift(shift), .offset(y_off),
        .lo(act_min), .hi(act_max), .out_valid(q_valid), .value(quantized)
    );

    reg [12:0] vec_pos;
    wire vec_valid;
    wire [15:0] vec_value;
    NpuVector vector_i (
        .clk(clk), .rst_n(rst_n), .table_load(state == LUT_READ && read_beat),
        .a_load(state == A_READ && read_beat), .b_load(state == B_READ && read_beat),
        .index(rd_index[13:0]), .data(M_AXI_RDATA), .mode(mode),
        .step(state == VECTOR), .pos(vec_pos), .valid(vec_valid), .value(vec_value)
    );

    wire [7:0] score_value;
    reg [13:0] score_count;
    NpuScores scores_i (
        .clk(clk), .rst_n(rst_n), .load(state == MAP_READ && read_beat),
        .index(rd_index[6:0]), .data(M_AXI_RDATA),
        .read(state == SCORES && read_beat), .ready(score_ready),
        .valid(score_valid), .value(score_value)
    );
    always @(posedge clk) begin
        if (state == SCORES_START) score_count <= 0;
        else if (score_valid) score_count <= score_count + 1'b1;
    end

    // Row sums use the full four bytes per beat.
    wire signed [31:0] s0 = {{24{M_AXI_RDATA[7]}}, M_AXI_RDATA[7:0]};
    wire signed [31:0] s1 = {{24{M_AXI_RDATA[15]}}, M_AXI_RDATA[15:8]};
    wire signed [31:0] s2 = {{24{M_AXI_RDATA[23]}}, M_AXI_RDATA[23:16]};
    wire signed [31:0] s3 = {{24{M_AXI_RDATA[31]}}, M_AXI_RDATA[31:24]};
    reg signed [31:0] sum;
    wire signed [31:0] next_sum = sum + (s0 + s1) + (s2 + s3);
    wire sum_write = state == SUM_READ && read_beat && &rd_index[6:0];
    always @(posedge clk) begin
        if (state == SUM_START || sum_write) sum <= 0;
        else if (state == SUM_READ && read_beat) sum <= next_sum;
    end

    // Transpose the column stream into a tile of up to 128 x 128 bytes.
    reg [6:0] out_row, out_col;
    reg [12:0] vec_count;
    reg [11:0] row_base;
    // Each 128-column FC tile contains two heads. V is written with
    // tokens contiguous, Q and K with the 64 channels contiguous.
    wire [11:0] head_offset = layout == 2 ? 12'd2000 : 12'd2048;
    wire [11:0] pair_addr = {1'b0,out_row,out_col[5:2]} +
                            (out_col[6] ? head_offset : 12'd0);
    wire [11:0] tile_addr = layout == 1 ? {out_col,out_row[6:2]} :
                            head_pair ? pair_addr : row_base + {7'b0,out_col[6:2]};
    wire [11:0] put_addr = score_valid ? score_count[13:2] :
                            sum_write ? {5'b0,rd_index[13:7]} :
                            vec_valid ? {1'b0,vec_count[12:2]} : tile_addr;
    wire [1:0] byte_sel = score_valid ? score_count[1:0] :
                          layout == 1 ? out_row[1:0] : out_col[1:0];
    wire [7:0] byte_in = score_valid ? score_value :
                         {1'b0,out_row} >= rows ? 8'd0 : quantized;
    wire [31:0] put_word = sum_write ? next_sum :
                           vec_valid ? {2{vec_value}} : {4{byte_in}};
    wire write_lane = {1'b0,out_row} < rows || layout == 1 || layout == 3;
    wire [3:0] enables = sum_write ? 4'hf :
                         vec_valid ? (vec_count[1] ? 4'hc : 4'h3) :
                         (score_valid || (q_valid && write_lane)) ? (4'b1 << byte_sel) : 4'b0;
    always @(posedge clk) begin
        if (state == START_MAC) begin
            out_row <= 0;
            out_col <= 0;
            row_base <= 0;
        end else if (q_valid) begin
            out_row <= out_row + 1'b1;
            row_base <= row_base + {6'b0,tile_cols[7:2]};
            if (&out_row) begin
                row_base <= 0;
                out_col <= out_col + 1'b1;
            end
        end
        if (state == B_START) begin
            vec_pos <= 0;
            vec_count <= 0;
        end else begin
            if (state == VECTOR) vec_pos <= vec_pos + 13'd2;
            if (vec_valid) vec_count <= vec_count + 13'd2;
        end
    end

    // Keep AW and W independent. Only advance the BRAM address when the
    // output register can accept a word, including across WREADY stalls.
    reg write_go;
    reg [7:0] wr_rows;
    reg [12:0] row_words, wr_left;
    reg [31:0] row_addr;
    reg [11:0] rd_addr;
    reg [8:0] beats;
    wire [8:0] wr_len = burst(M_AXI_AWADDR, {4'b0,wr_left});
    assign M_AXI_AWLEN = wr_len[7:0] - 1'b1;
    wire fetch_word = beats != 0 && (!M_AXI_WVALID || M_AXI_WREADY);
    wire wr_done = M_AXI_BVALID && wr_left == {4'b0,wr_len} && wr_rows == 1;
    (* ram_style="block" *) reg [31:0] tile [0:4095];
    always @(posedge clk) begin
        if (enables[0]) tile[put_addr][7:0]   <= put_word[7:0];
        if (enables[1]) tile[put_addr][15:8]  <= put_word[15:8];
        if (enables[2]) tile[put_addr][23:16] <= put_word[23:16];
        if (enables[3]) tile[put_addr][31:24] <= put_word[31:24];
        if (fetch_word) M_AXI_WDATA <= tile[rd_addr];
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
            wr_rows <= (op == 12 && !packed_fc) ? rows : 8'd1;
            rd_addr <= 0;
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
    wire [13:0] vec_bytes = {chunk,9'd0};
    always @(posedge clk) begin
        rd_go <= 0;
        write_go <= 0;
        NPU_done <= 0;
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
                        stride <= layout == 4 ? 12'd512 : rs2_i[11:0];
                        NPU_done <= 0;
                        state <= START_X;
                    end
                    13: begin
                        mode <= rs1_i[1:0];
                        rows <= 125;
                        NPU_done <= 0;
                        state <= LUT_START;
                    end
                    14: begin
                        NPU_done <= 0;
                        state <= SUM_START;
                    end
                    15: begin
                        rows <= 8;
                        NPU_done <= 0;
                        state <= MAP_START;
                    end
                    default: if (funct3_i[2:0] == 0)
                        NPU_out <= rs1_i + rs2_i + funct7_i;
                endcase
            end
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
            START_MAC: begin
                rd_go <= 1;
                rd_base <= src_b;
                rd_words <= weights_words;
                state <= MAC;
            end
            MAC: if (step && last_k && last_col) state <= DRAIN;
            DRAIN: if (q_valid && &out_row && {1'b0,out_col} == tile_cols-1'b1) begin
                write_go <= 1;
                row_words <= packed_fc ? (layout == 2 ? 13'd4000 : 13'd4096)
                                       : {7'b0,tile_cols[7:2]};
                state <= STORE;
            end
            LUT_START: begin
                rd_go <= 1;
                rd_base <= params;
                rd_words <= 16384;
                state <= LUT_READ;
            end
            LUT_READ: if (read_end) state <= A_START;
            A_START: begin
                rd_go <= 1;
                rd_base <= src_a;
                case (mode)
                    0: rd_words <= {5'b0,vec_bytes[13:2]};
                    3: rd_words <= 128;
                    default: rd_words <= 4;
                endcase
                state <= A_READ;
            end
            A_READ: if (read_end) state <= B_START;
            B_START: begin
                rd_go <= 1;
                rd_base <= src_b;
                rd_words <= mode == 2 ? 17'd128 : {5'b0,vec_bytes[13:2]};
                state <= B_READ;
            end
            B_READ: if (read_end) state <= VECTOR;
            VECTOR: if ({1'b0,vec_pos} == vec_bytes-13'd2) state <= VECTOR_END;
            VECTOR_END: if (vec_valid && {1'b0,vec_count} == vec_bytes-13'd2) begin
                write_go <= 1;
                row_words <= {1'b0,vec_bytes[13:2]};
                state <= STORE;
            end
            MAP_START: begin
                rd_go <= 1;
                rd_base <= src_b;
                rd_words <= 96;
                state <= MAP_READ;
            end
            MAP_READ: if (read_end) state <= SCORES_START;
            SCORES_START: begin
                rd_go <= 1;
                rd_base <= src_a;
                rd_words <= 4000;
                state <= SCORES;
            end
            SCORES: if (score_valid && score_count == 15999) begin
                write_go <= 1;
                row_words <= 4000;
                state <= STORE;
            end
            SUM_START: begin
                rd_go <= 1;
                rd_base <= src_a;
                rd_words <= 16000;
                state <= SUM_READ;
            end
            SUM_READ: if (read_end) begin
                write_go <= 1;
                row_words <= 125;
                state <= STORE;
            end
            STORE: if (wr_done) begin
                if (op == 12 && cols_left > 128) begin
                    cols_left <= cols_left - 128;
                    dst <= dst + (packed_fc ? (layout == 2 ? 16000 : 16384) : 128);
                    src_b <= src_b + {13'b0,weights_words,2'b0};
                    if (params != 0) params <= params + 512;
                    state <= TILE;
                end else if (op == 13 && rows > 16) begin
                    rows <= rows - 16;
                    dst <= dst + 8192;
                    if (mode != 3) src_a <= src_a + (mode == 0 ? 8192 : 16);
                    if (mode != 2) src_b <= src_b + 8192;
                    state <= A_START;
                end else if (op == 15 && rows > 1) begin
                    rows <= rows - 1'b1;
                    src_a <= src_a + 16000;
                    dst <= dst + 16000;
                    state <= SCORES_START;
                end else state <= FINISH;
            end
            FINISH: begin
                NPU_out <= {31'b0,bus_error};
                NPU_done <= 1;
                state <= IDLE;
            end
            default: state <= IDLE;
        endcase
    end
endmodule
