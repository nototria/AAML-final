`include "riscv_defs.v"
module Exec(
    input clk
    ,input rst_n
    
    ,input en
    ,input clear
    
    ,input is_impl_i
    ,input pc_valid_i
    ,input [31:0] pc_i
    ,input [31:0] pc_p4_i
    ,input [31:0] inst_i
    ,input  wire [31:0] reg_rd_data1_i
    ,input  wire [31:0] reg_rd_data2_i
    
    ,input  wire [31:0] imm_i
    
    ,input  wire [4:0]  rd_i
    ,input  wire [4:0]  rs1_i
    ,input  wire [4:0]  rs2_i
    ,input  wire [4:0]  rs3_i
    // reg
    ,input wire        reg_wr_en_i
    ,input wire [2:0]  reg_w_sel_i
    // mem
    ,input wire        mem_wr_en_i
    ,input wire        mem_rd_en_i
    ,input wire [3:0]  mem_ctrl_i
    // Br and Jump
    ,input wire        is_j_i
    ,input wire        is_br_i
    // Check the return prediction using the ID operands.
    ,input wire        ras_predicted_i
    ,input wire [31:0] ras_predicted_pc_i
    ,input wire        jalr_target_valid_i
    // ALU
    ,input wire        ALU_sel1_i
    ,input wire        ALU_sel2_i
    ,input wire [3:0]  ALU_ctrl_i
    // cmp
    ,input wire [2:0]  cmp_op_i
    
    // MUL/DIV
    ,input wire is_MUL_DIV_i
    ,input wire [2:0] MUL_DIV_ctrl_i

    // csr
    ,input wire [11:0] csr_addr_i

    ,input wire is_csr_i

    // npu
    ,input wire is_npu_i

    // bypass
    ,input wire [1:0] bypass_sel_i
    // fence
    ,input wire fetch_invalid_i

    // forwarding
    ,input [1:0]  fwd1_sel_i
    ,input [1:0]  fwd2_sel_i
    ,input [31:0] MEM_fwd_data_i
    ,input [31:0] wb_data_i
//=================================
    // output
    // data
    ,output wire         is_impl_o
    ,output  wire        pc_valid_o
    ,output  wire [31:0] pc_o
    ,output  wire [31:0] pc_p4_o
    ,output wire [31:0] inst_o
    
    ,output wire [31:0] reg_fwd_data1_o
    ,output wire [31:0] reg_fwd_data2_o
    
    ,output wire [31:0] imm_o
    
    ,output wire [4:0]  rd_o
    ,output wire [4:0]  rs1_o
    ,output wire [4:0]  rs2_o
    ,output wire [4:0]  rs3_o
    
    // reg
    ,output wire        reg_wr_en_o
    ,output wire [2:0]  reg_w_sel_o
    // mem
    ,output wire        mem_wr_en_o
    ,output wire        mem_rd_en_o
    ,output wire [3:0]  mem_ctrl_o
    // Br and Jump
    ,output wire        is_j_o
    ,output wire        is_br_o
    ,output wire        ras_predicted_o
    ,output wire        jalr_target_valid_o
    ,output reg  [ 5:0] jalr_error_o
    // ALU
    ,output wire [3:0]  ALU_ctrl_o
    ,output wire [31:0] ALU_o
    ,output wire [31:0] target_sum_o
    ,output wire [31:0] launch_a_o, launch_b_o
    // Branch
    ,output wire [2:0]  cmp_op_o
    ,output wire        br_equal_o
    ,output wire        br_less_o
    ,output wire        br_taken_o

    // load/store address + mask + rotated store-data, computed here instead of lsu.v (Phase 1 roadmap)
    ,output wire [31:0] mem_addr_o
    ,output wire [ 3:0] mem_mask_o
    ,output wire [31:0] mem_data_wr_o
    // cacheable-address classification, computed here instead of MEM.v (Phase 1 roadmap)
    ,output wire         mem_cacheable_o

    // MUL/DIV
    ,output wire is_MUL_DIV_o
    ,output wire [2:0] MUL_DIV_ctrl_o

    // csr
    ,output wire [31:0] csr_rd_data_o

    // npu
    ,output wire is_npu_o

    ,output wire [1:0] bypass_sel_o
    ,output wire [31:0] bypass_o

    ,output wire fetch_invalid_o
// EX control
    ,output wire EX_start_o
    ,output wire MUL_DIV_start_o
    ,output wire NPU_start_o
    ,output wire mem_req_o
    
    ,input wire MUL_done_i
    ,input wire DIV_done_i
    ,input wire NPU_done_i
    
    ,output wire EX_done_o
);
wire [31:0] reg_rd_data1_o;
wire [31:0] reg_rd_data2_o;

wire ALU_sel2_o;


wire [11:0] csr_addr_o;

// Pure operands and ALU function bits are ignored in bubbles.
// Keep the flush on valid bits and side-effect enables.
PipelineRegister #(.WIDTH( 1)) reg_is_impl   (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .data_i(is_impl_i),   .data_o(is_impl_o));
PipelineRegister #(.WIDTH( 1)) reg_pc_valid  (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .data_i(pc_valid_i),   .data_o(pc_valid_o));
PipelineRegister #(.WIDTH(32)) reg_inst      (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(inst_i),     .data_o(inst_o));
PipelineRegister #(.WIDTH(32)) reg_pc        (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(pc_i),      .data_o(pc_o));
PipelineRegister #(.WIDTH(32)) reg_pc_p4     (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(pc_p4_i),   .data_o(pc_p4_o));

PipelineRegister #(.WIDTH(32)) reg_rd_data1  (.clk(clk), .rst_n(rst_n), .clear(1'b0), .en(en),  .data_i(reg_rd_data1_i), .data_o(reg_rd_data1_o));
PipelineRegister #(.WIDTH(32)) reg_rd_data2  (.clk(clk), .rst_n(rst_n), .clear(1'b0), .en(en),  .data_i(reg_rd_data2_i), .data_o(reg_rd_data2_o));

PipelineRegister #(.WIDTH(32)) reg_imm       (.clk(clk), .rst_n(rst_n), .clear(1'b0), .en(en),  .data_i(imm_i),      .data_o(imm_o));
PipelineRegister #(.WIDTH(5))  reg_rd        (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(rd_i),       .data_o(rd_o));
PipelineRegister #(.WIDTH(5))  reg_rs1       (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(rs1_i),      .data_o(rs1_o));
PipelineRegister #(.WIDTH(5))  reg_rs2       (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(rs2_i),      .data_o(rs2_o));
PipelineRegister #(.WIDTH(5))  reg_rs3       (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(rs3_i),      .data_o(rs3_o));

// control
PipelineRegister #(.WIDTH(1))  reg_reg_wr_en (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(reg_wr_en_i), .data_o(reg_wr_en_o));
PipelineRegister #(.WIDTH(3))  reg_reg_w_sel (.clk(clk), .rst_n(rst_n), .clear(1'b0), .en(en),  .data_i(reg_w_sel_i), .data_o(reg_w_sel_o));
// mem
PipelineRegister #(.WIDTH(1))  reg_mem_rd_en (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(mem_rd_en_i), .data_o(mem_rd_en_o));
PipelineRegister #(.WIDTH(1))  reg_mem_wr_en (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(mem_wr_en_i), .data_o(mem_wr_en_o));
PipelineRegister #(.WIDTH(4))  reg_mem_ctrl  (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(mem_ctrl_i), .data_o(mem_ctrl_o));
// Br and Jump
PipelineRegister #(.WIDTH(1))  reg_is_j      (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(is_j_i), .data_o(is_j_o));
PipelineRegister #(.WIDTH(1))  reg_is_br     (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(is_br_i), .data_o(is_br_o));
PipelineRegister #(.WIDTH(1))  reg_ras_predicted    (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(ras_predicted_i),    .data_o(ras_predicted_o));
PipelineRegister #(.WIDTH(1))  reg_jalr_target_valid (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .data_i(jalr_target_valid_i), .data_o(jalr_target_valid_o));

// Check ((A + B) & ~3) == P without a carry chain. A correct bit P[i]
// implies carry-in A[i] ^ B[i] ^ P[i]. Substituting that value into
// the full adder gives carry-out majority(A[i], B[i], ~P[i]).
// Compare adjacent bits independently, seeded by the true carry into
// bit 2. Bits 0 and 1 of the predicted PC must both be zero.
wire [31:0] ja = reg_rd_data1_i;
wire [31:0] jb = imm_i;
wire [31:0] jp = ras_predicted_pc_i;
wire jc2 = (ja[1] & jb[1]) | ((ja[1] | jb[1]) & ja[0] & jb[0]);
wire [31:3] jc = (ja[30:2] & jb[30:2]) |
                 ((ja[30:2] | jb[30:2]) & ~jp[30:2]);
(* keep = "true" *) wire [31:2] jalr_mismatch;
assign jalr_mismatch = ja[31:2] ^ jb[31:2] ^ jp[31:2] ^ {jc, jc2};

// A clear already invalidates ras_predicted_o. Only the final OR
// of these six groups is needed in EX.
always @(posedge clk)
    if (en)
        jalr_error_o <= {|jp[1:0], |jalr_mismatch[31:26],
                         |jalr_mismatch[25:20], |jalr_mismatch[19:14],
                         |jalr_mismatch[13:8], |jalr_mismatch[7:2]};

// ALU
PipelineRegister #(.WIDTH(1))  reg_ALU_sel2  (.clk(clk), .rst_n(rst_n), .clear(1'b0), .en(en),  .data_i(ALU_sel2_i), .data_o(ALU_sel2_o));
PipelineRegister #(.WIDTH(4))  reg_ALU_ctrl  (.clk(clk), .rst_n(rst_n), .clear(1'b0), .en(en),  .data_i(ALU_ctrl_i), .data_o(ALU_ctrl_o));
// cmp
PipelineRegister #(.WIDTH(3))  reg_cmp_op    (.clk(clk), .rst_n(rst_n), .clear(1'b0), .en(en),  .data_i(cmp_op_i), .data_o(cmp_op_o));
// MUL/DIV
PipelineRegister #(.WIDTH(1))  reg_is_MUL_DIV (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(is_MUL_DIV_i), .data_o(is_MUL_DIV_o));
PipelineRegister #(.WIDTH(3))  reg_MUL_DIV_ctrl (.clk(clk), .rst_n(rst_n), .clear(1'b0), .en(en),  .data_i(MUL_DIV_ctrl_i), .data_o(MUL_DIV_ctrl_o));
// csr
PipelineRegister #(.WIDTH(12)) reg_csr_addr  (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(csr_addr_i), .data_o(csr_addr_o));

// vpu
PipelineRegister #(.WIDTH(1))  reg_is_npu    (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(is_npu_i), .data_o(is_npu_o));
// bypass
PipelineRegister #(.WIDTH(2))  reg_bypass_sel (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(bypass_sel_i), .data_o(bypass_sel_o));
// Fence
PipelineRegister #(.WIDTH(1))  reg_fetch_invalid (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en),  .data_i(fetch_invalid_i), .data_o(fetch_invalid_o));


// Forwarding selectors travel with their source operands. A bubble
// selects unused local operands. Multi-cycle operations capture
// the selected data once, before MEM and WB can advance again.
reg [1:0] EX_fwd1_sel, EX_fwd2_sel;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        EX_fwd1_sel <= 2'd1;
        EX_fwd2_sel <= 2'd1;
    end else if (en) begin
        EX_fwd1_sel <= clear ? 2'd1 : fwd1_sel_i;
        EX_fwd2_sel <= clear ? 2'd1 : fwd2_sel_i;
    end
end

wire [31:0] current_fwd_data1;
wire [31:0] current_fwd_data2;

// 0 = WB, 1 = register file, 2 = MEM (see ForwardUnit.v)
reg [31:0] fwd1_r, fwd2_r;
always @(*) begin
    case (EX_fwd1_sel)
        2'd0:    fwd1_r = wb_data_i;
        2'd2:    fwd1_r = MEM_fwd_data_i;
        default: fwd1_r = reg_rd_data1_o;
    endcase
    case (EX_fwd2_sel)
        2'd0:    fwd2_r = wb_data_i;
        2'd2:    fwd2_r = MEM_fwd_data_i;
        default: fwd2_r = reg_rd_data2_o;
    endcase
end
assign current_fwd_data1 = fwd1_r;
assign current_fwd_data2 = fwd2_r;

// EX start control

// start logic
/*
set to 0 if
    - first cycle of execution
    - not executing
set to 1 if
    - not the first cycle of execution
*/
reg started;
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) started <= 0;
    else begin
        if(en || !(pc_valid_o && is_impl_o)) started <= 0;
        else if((pc_valid_o && is_impl_o) && !started)
            started <= 1;
    end
end
assign EX_start_o = (!started) && (pc_valid_o && is_impl_o);

reg [31:0] held_fwd_data1;
reg [31:0] held_fwd_data2;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        held_fwd_data1 <= 32'd0;
        held_fwd_data2 <= 32'd0;
    end else if (!started) begin
        held_fwd_data1 <= current_fwd_data1;
        held_fwd_data2 <= current_fwd_data2;
    end
end

assign reg_fwd_data1_o = started ? held_fwd_data1 : current_fwd_data1;
assign reg_fwd_data2_o = started ? held_fwd_data2 : current_fwd_data2;
// ====================================================================

// The WB bypass selected by decode already has its value in MEM.
// A consumer of a pending load waits in ID. Capture that bypass
// alongside the local operands, leaving just the live EX bypass
// before the adder and barrel shifter.
reg [31:0] local_a, local_b;
reg alu_mem_a, alu_mem_b;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        local_a <= 0;
        local_b <= 0;
        alu_mem_a <= 0;
        alu_mem_b <= 0;
    end else if (en) begin
        local_a <= !ALU_sel1_i ? pc_i :
                   fwd1_sel_i == 2'd0 ? MEM_fwd_data_i : reg_rd_data1_i;
        local_b <= ALU_sel2_i ? imm_i :
                   fwd2_sel_i == 2'd0 ? MEM_fwd_data_i : reg_rd_data2_i;
        alu_mem_a <= ALU_sel1_i && fwd1_sel_i == 2'd2;
        alu_mem_b <= !ALU_sel2_i && fwd2_sel_i == 2'd2;
    end
end
wire [31:0] ALU_src1 = alu_mem_a ? MEM_fwd_data_i : local_a;
wire [31:0] ALU_src2 = alu_mem_b ? MEM_fwd_data_i : local_b;
// Branches and JAL select PC. JALR selects the forwarded register.
assign target_sum_o = ALU_src1 + imm_o;

assign MUL_DIV_start_o = EX_start_o && is_MUL_DIV_o;
assign NPU_start_o = EX_start_o && is_npu_o;
// Memory operations complete EX on their first cycle. Register the
// launch condition at decode to shorten the path to fetch admission.
wire mem_op_in = mem_wr_en_i || mem_rd_en_i ||
                 mem_ctrl_i[1:0] == 2'b11 || mem_ctrl_i[2:1] == 2'b11;
PipelineRegister #(.WIDTH(1)) reg_mem_req(
    .clk(clk), .rst_n(rst_n), .clear(clear), .en(en),
    .data_i(pc_valid_i && is_impl_i && mem_op_in), .data_o(mem_req_o)
);

// Load/store address + byte mask + rotated store-data =====
// decode mirrors lsu.v's former lb_inst/lh_inst/.../sw_inst (now computed here, one cycle earlier)
wire mem_is_lb_w = (mem_ctrl_o[2:0] == 3'b001) & mem_rd_en_o & mem_req_o;
wire mem_is_lh_w = (mem_ctrl_o[2:0] == 3'b010) & mem_rd_en_o & mem_req_o;
wire mem_is_lw_w = (mem_ctrl_o[2:0] == 3'b100) & mem_rd_en_o & mem_req_o;
wire mem_is_sb_w = (mem_ctrl_o[2:0] == 3'b001) & mem_wr_en_o & mem_req_o;
wire mem_is_sh_w = (mem_ctrl_o[2:0] == 3'b010) & mem_wr_en_o & mem_req_o;
wire mem_is_sw_w = (mem_ctrl_o[2:0] == 3'b100) & mem_wr_en_o & mem_req_o;

assign mem_addr_o = reg_fwd_data1_o + imm_o;

// Classify the direct D-cache path before registering the address. Only
// plain cacheable loads and stores that fit the existing fast-path masks
// may bypass the LSU. Halfword accesses at offset 1 still fit one word.
localparam [31:0] D_ADDR_MIN = 32'h6000_0000;
localparam [31:0] D_ADDR_MAX = 32'hFFFF_FFFF;
wire split_half = (mem_addr_o[1:0] == 2'b11) && (mem_ctrl_o[2:0] == 3'b010);
wire unaligned_word = (mem_addr_o[1:0] != 2'b00) && (mem_ctrl_o[2:0] == 3'b100);
assign mem_cacheable_o = (mem_addr_o >= D_ADDR_MIN) && (mem_addr_o <= D_ADDR_MAX)
                      && (mem_rd_en_o || mem_wr_en_o) && !split_half && !unaligned_word;

reg [31:0] mem_data_wr_r;
reg [ 3:0] mem_mask_r;
always @(*) begin
    mem_mask_r = 4'b0000; mem_data_wr_r = 32'b0;
    if (mem_is_sw_w) begin
        case (mem_addr_o[1:0])
        2'b11:   mem_data_wr_r = {reg_fwd_data2_o[7:0], 24'h0};
        2'b10:   mem_data_wr_r = {reg_fwd_data2_o[15:0], 16'h0};
        2'b01:   mem_data_wr_r = {reg_fwd_data2_o[23:0], 8'h0};
        2'b00:   mem_data_wr_r = reg_fwd_data2_o;
        endcase
    end else if (mem_is_sh_w) begin
        case (mem_addr_o[1:0])
        2'b11:   mem_data_wr_r = {reg_fwd_data2_o[7:0], 24'h0};
        2'b10:   mem_data_wr_r = {reg_fwd_data2_o[15:0], 16'h0};
        2'b01:   mem_data_wr_r = {8'h0, reg_fwd_data2_o[15:0], 8'h0};
        2'b00:   mem_data_wr_r = {16'h0, reg_fwd_data2_o[15:0]};
        endcase
    end else if (mem_is_sb_w) begin
        case (mem_addr_o[1:0])
        2'b11:   mem_data_wr_r = {reg_fwd_data2_o[7:0], 24'h0};
        2'b10:   mem_data_wr_r = {{8'h0, reg_fwd_data2_o[7:0]}, 16'h0};
        2'b01:   mem_data_wr_r = {{16'h0, reg_fwd_data2_o[7:0]}, 8'h0};
        2'b00:   mem_data_wr_r = {24'h0, reg_fwd_data2_o[7:0]};
        endcase
    end

    if (mem_is_sw_w || mem_is_lw_w) begin
        case (mem_addr_o[1:0])
        2'b11: mem_mask_r = 4'b1000; 2'b10: mem_mask_r = 4'b1100;
        2'b01: mem_mask_r = 4'b1110; 2'b00: mem_mask_r = 4'b1111;
        endcase
    end else if (mem_is_sh_w || mem_is_lh_w) begin
        case (mem_addr_o[1:0])
        2'b11: mem_mask_r = 4'b1000; 2'b10: mem_mask_r = 4'b1100;
        2'b01: mem_mask_r = 4'b0110; 2'b00: mem_mask_r = 4'b0011;
        endcase
    end else if (mem_is_sb_w || mem_is_lb_w) begin
        case (mem_addr_o[1:0])
        2'b11: mem_mask_r = 4'b1000; 2'b10: mem_mask_r = 4'b0100;
        2'b01: mem_mask_r = 4'b0010; 2'b00: mem_mask_r = 4'b0001;
        endcase
    end
end
assign mem_mask_o    = mem_mask_r;
assign mem_data_wr_o = mem_data_wr_r;

// ALU =========================
ALU_top m_ALU(
    .ALU_ctrl(ALU_ctrl_o),
    .a(ALU_src1),
    .b(ALU_src2),
    .is_imm_i(ALU_sel2_o),
    
    .out(ALU_o)
);

// BypassUnit ==================
BypassUnit m_BypassUnit(
    .bypass_sel(bypass_sel_o),
    .imm(imm_o),
    .reg_data1(reg_fwd_data1_o),
    .result_o(bypass_o)
);

// Branch Unit =================
// A WB bypass selected in ID always comes from MEM_result. An
// instruction that consumes a pending load has to wait in ID. Fold
// this bypass into the branch registers so the comparison only
// needs to choose between the captured operand and a live EX result.
// Branches and MUL/DIV consume these operands only in the first
// EX cycle, so bubbles and long instructions need no clear or hold.
reg [31:0] branch_src1, branch_src2;
always @(posedge clk) begin
    branch_src1 <= (fwd1_sel_i == 2'd0) ? MEM_fwd_data_i : reg_rd_data1_i;
    branch_src2 <= (fwd2_sel_i == 2'd0) ? MEM_fwd_data_i : reg_rd_data2_i;
end

// The first EX cycle always follows a capture in ID. These local
// selector copies only drive the comparators and the launch ports.
// Do not route the pipeline clear or stall across their inputs.
(* max_fanout = 12 *) reg take_mem_a, take_mem_b;
always @(posedge clk) begin
    take_mem_a <= fwd1_sel_i[1];
    take_mem_b <= fwd2_sel_i[1];
end
wire [31:0] compare_a = take_mem_a ? MEM_fwd_data_i : branch_src1;
wire [31:0] compare_b = take_mem_b ? MEM_fwd_data_i : branch_src2;

// Keep a separate pair of selectors for MUL and DIV so routing to
// the CPU's DSPs does not load the branch comparator inputs.
(* keep = "true" *) reg use_mul_mem_a, use_mul_mem_b;
always @(posedge clk) begin
    use_mul_mem_a <= is_MUL_DIV_i && fwd1_sel_i[1];
    use_mul_mem_b <= is_MUL_DIV_i && fwd2_sel_i[1];
end
assign launch_a_o = use_mul_mem_a ? MEM_fwd_data_i : branch_src1;
assign launch_b_o = use_mul_mem_b ? MEM_fwd_data_i : branch_src2;
BranchUnit m_Branch(
    .is_br(is_br_o),
    .is_j(is_j_o),
    .cmp_op(cmp_op_o),
    // Branches resolve on the first EX cycle, before any operand hold.
    .reg_rd_data1(compare_a),
    .reg_rd_data2(compare_b),

    .equal_o(br_equal_o),
    .less_o(br_less_o),
    .br_taken(br_taken_o)
);

// CSR =========================
CSR m_CSR(
    .clk(clk),
    .rst_n(rst_n),
    .csr_rd_addr_i(csr_addr_o),
    .csr_rd_data_o(csr_rd_data_o)
);


// Only a valid MUL, DIV or NPU operation can wait in EX. Decode
// that condition before the high-fanout stage enable. Loads, stores
// and fences depart on dispatch while MEM tracks their completion.
wire wait_for_result;
PipelineRegister #(.WIDTH(1)) reg_wait_for_result(
    .clk(clk), .rst_n(rst_n), .en(en), .clear(clear),
    .data_i(pc_valid_i && (is_MUL_DIV_i || is_npu_i)),
    .data_o(wait_for_result)
);
wire arithmetic_done = is_MUL_DIV_o &&
    (MUL_DIV_ctrl_o[2] ? DIV_done_i : MUL_done_i);
assign EX_done_o = !wait_for_result || arithmetic_done || NPU_done_i;

endmodule
