`include "riscv_defs.v"
module ALU_top(
    input [3:0] ALU_ctrl,
    input [31:0] a,
    input [31:0] b,
    input        is_imm_i,
    output reg [31:0] out
);
    // Never send the conditional two's complement through the shifter.
    // Subtraction uses the adder's carry input instead of a second adder.
    wire sub = ALU_ctrl == `ALU_SUB;
    wire [31:0] sum = a + (b ^ {32{sub}}) + {31'b0, sub};
    wire signed [32:0] right_src = {(ALU_ctrl == `ALU_SHIFTR_ARITH) & a[31], a};
    wire signed [32:0] right = right_src >>> b[4:0];
    wire [31:0] left = a << b[4:0];

    always @(*) begin
        case (ALU_ctrl)
            `ALU_ADD, `ALU_SUB: out = sum;
            `ALU_AND: out = a & b;
            `ALU_OR: out = a | b;
            `ALU_XOR: out = a ^ b;
            `ALU_SHIFTL: out = left;
            `ALU_SHIFTR, `ALU_SHIFTR_ARITH: out = right[31:0];
            `ALU_LESS_THAN: out = {31'b0, a < b};
            `ALU_LESS_THAN_SIGNED: out = {31'b0, $signed(a) < $signed(b)};
            default: out = 32'd0;
        endcase
    end
endmodule
