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
	input wr_dty,
    input [3:0]mask, //
    input [8:0]index, write_index, lookup_index, scan_index,
    input [2:0]word_offset, // equal to the first three of 5 bits offset.
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
	input dty_i,
    
    output [255:0]mem_data_o,
    output scan_dirty,
    output dty_o
);
    // Read the lookup and fence indices in parallel. Neither read
    // address has to wait for the cache-state write address mux.
    (* ram_style="distributed" *) reg dirty [0:511];
    integer i;
    initial begin
        for (i = 0; i < 512; i = i + 1) begin
            dirty[i] = 0;
        end
    end
    // Register each update before it drives the RAM write enables.
    // Both read ports see the newest value while the update is pending.
    // The cache survives reset, so the pending update does too.
    reg dirty_we_q = 1'b0;
    reg [8:0] dirty_index_q;
    reg dirty_data_q;
    always @(posedge clk) begin
        if (dirty_we_q)
            dirty[dirty_index_q] <= dirty_data_q;
        dirty_we_q <= wr_dty;
        dirty_index_q <= index;
        dirty_data_q <= dty_i;
    end
    // Only a valid store hit or a successful refill replay can set
    // dirty. Each invalidation also clears dirty or requires a clean
    // line, so the fence walk needs just the dirty array.
    assign scan_dirty = (dirty_we_q && scan_index == dirty_index_q) ?
                        dirty_data_q : dirty[scan_index];
    assign dty_o = (dirty_we_q && lookup_index == dirty_index_q) ?
                   dirty_data_q : dirty[lookup_index];

    data_block32B d_arr (.clk(clk), .cpu_wr(cpu_wr), .mem_wr(mem_wr), .mask(mask), .index(index), .write_index(write_index), .word_offset(word_offset), .cpu_data_i(cpu_data_i), .mem_data_i(mem_data_i), .mem_data_o(mem_data_o));
    
    // input logic //
    
    
    // output logic //
    
endmodule