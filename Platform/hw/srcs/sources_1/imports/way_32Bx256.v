`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:37:30 PM
// Design Name: 
// Module Name: way_32Bx256
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module way_32Bx256(
    input clk,
	input rst_n,
	input invalidate,
    input write,
    input wr_vld,
    input [18:0]tag_i,
    input [7:0]index,
    input [2:0]word_offset, // equal to the first three of 5 bits offset.
    input [255:0]mem_data,
    input vld_i,
    output reg [18:0]tag_o,
    output [31:0]cpu_inst_o,
    output reg vld_o
);
    // The data RAM returns the previous set. icache_plus accepts a hit
    // only when sram_ready confirms that its index still matches. Read
    // the tag and valid bit on that edge too. Forward updates in the
    // same order as the backing arrays, including invalidate on refill.
    wire [18:0] tag;
    wire valid;
    always @(posedge clk)
        tag_o <= write ? tag_i : tag;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            vld_o <= 1'b0;
        else if (invalidate)
            vld_o <= 1'b0;
        else
            vld_o <= wr_vld ? vld_i : valid;
    end

    vld_block1bx256 v_arr(.clk(clk), .rst_n(rst_n), .invalidate(invalidate), .write(wr_vld), .vld_i(vld_i), .index(index), .vld_o(valid));
    tag_block19bx256 t_arr (.clk(clk), .write(write), .index(index), .tag_i(tag_i), .tag_o(tag));
    data_block32Bx256 d_arr (.clk(clk), .mem_wr(write), .index(index), .word_ofs(word_offset), .mem_data(mem_data), .cpu_inst_o(cpu_inst_o));
endmodule
