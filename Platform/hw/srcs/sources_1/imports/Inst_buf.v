module Inst_buf #(
    parameter FETCH_RESERVED = 0
) (
    input clk,
    input rst_n,
    
    input         push_valid_i,
    input [31:0]  push_pc_i,
    input [31:0]  push_inst_i,
    input         push_pred_taken_i,
    output        push_ready_o,
    output        almost_full_o, 
    
    input         flush,
    
    output        inst_rdy_o,
    output [31:0] inst_pc_o,
    output [31:0] inst_o,
    output        inst_pred_taken_o,
    input         req_inst_i
);
    // Each accepted fetch carries its address, instruction and prediction
    // together. The extra pointer bit distinguishes full from empty.
    (* ram_style = "distributed" *) reg [64:0] entries [0:15];
    reg [4:0] wr_ptr, rd_ptr;
    wire [4:0] count = wr_ptr - rd_ptr;
    assign inst_rdy_o = wr_ptr != rd_ptr;
    assign push_ready_o = !count[4];
    assign almost_full_o = count >= 5'd14;
    assign {inst_pc_o, inst_o, inst_pred_taken_o} =
        inst_rdy_o ? entries[rd_ptr[3:0]] : 65'd0;

    // Fetch_ctrl stops issuing at 14 entries. There is at most one
    // outstanding response, so this producer always has space to push.
    // In that configuration a late pop only advances the read pointer.
    wire pop = req_inst_i && inst_rdy_o;
    wire push = push_valid_i && (FETCH_RESERVED || push_ready_o || pop);
    always @(posedge clk)
        if (push)
            entries[wr_ptr[3:0]] <= {push_pc_i, push_inst_i, push_pred_taken_i};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr <= 5'd0;
            rd_ptr <= 5'd0;
        end else if (flush) begin
            wr_ptr <= 5'd0;
            rd_ptr <= 5'd0;
        end else begin
            if (push)
                wr_ptr <= wr_ptr + 5'd1;
            if (pop)
                rd_ptr <= rd_ptr + 5'd1;
        end
    end
endmodule
