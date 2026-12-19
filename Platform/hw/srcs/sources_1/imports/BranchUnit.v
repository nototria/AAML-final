module BranchUnit (
    input is_br,
    input is_j,
    
    input [2:0] cmp_op,
    input signed [31:0] reg_rd_data1,
    input signed [31:0] reg_rd_data2,

    output equal_o,
    output less_o,
    output br_taken // inst br taken
);
// 0 beq
// 1 bne
// 2 blt
// 3 bge
// 4 bltu
// 5 bgeu

// Bias the sign bit for a signed comparison. Equality is independent
// of signedness. Both raw predicates also feed redirect selection.
assign equal_o = reg_rd_data1 == reg_rd_data2;
assign less_o = {reg_rd_data1[31] ^ cmp_op[1], reg_rd_data1[30:0]} <
                {reg_rd_data2[31] ^ cmp_op[1], reg_rd_data2[30:0]};
wire pred = (cmp_op[2:1] == 2'b00) ? equal_o : less_o;
assign br_taken = (cmp_op[2:1] != 2'b11) &&
                  (is_j || (is_br && (pred ^ cmp_op[0])));

endmodule
