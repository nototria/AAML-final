`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:55:42 PM
// Design Name: 
// Module Name: way_32Bx512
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



module way_32Bx512(
    input clk,
    input cpu_wr,
    input mem_wr,
	input wr_vld,
	input wr_dty,
    input [3:0]mask, //
    input [8:0]index, lookup_index, scan_index,
    input [2:0]word_offset, // equal to the first three of 5 bits offset.
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
	input vld_i,
	input dty_i,
    
    output [255:0]mem_data_o,
    output scan_dirty,
    output dty_o
);
    // Read the lookup and fence indices in parallel. Neither read
    // address has to wait for the cache-state write address mux.
    (* ram_style="distributed" *) reg vld [0:511];
    (* ram_style="distributed" *) reg dirty [0:511];
    integer i;
    initial begin
        for (i = 0; i < 512; i = i + 1) begin
            vld[i] = 0;
            dirty[i] = 0;
        end
    end
    always @(posedge clk) begin
        if (wr_vld) vld[index] <= vld_i;
        if (wr_dty) dirty[index] <= dty_i;
    end
    assign scan_dirty = vld[scan_index] && dirty[scan_index];
    assign dty_o = dirty[lookup_index];

    data_block32B d_arr (.clk(clk), .cpu_wr(cpu_wr), .mem_wr(mem_wr), .mask(mask), .index(index), .word_offset(word_offset), .cpu_data_i(cpu_data_i), .mem_data_i(mem_data_i), .mem_data_o(mem_data_o));
    
    // input logic //
    
    
    // output logic //
    
endmodule