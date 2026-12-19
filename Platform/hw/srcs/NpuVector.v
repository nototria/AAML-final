`timescale 1ns / 1ps

// Two consecutive byte lookups per cycle. The table uses one of its two
// read ports to load 32-bit words while computation is idle.
module NpuVector (
    input clk, input rst_n,
    input table_load, input a_load, input b_load, input [13:0] index,
    input [31:0] data, input [1:0] mode,
    input step, input [12:0] pos,
    output valid, output reg [15:0] value
);
    (* ram_style="block" *) reg [31:0] lookup [0:16383];
    (* ram_style="block" *) reg [31:0] a [0:2047], b [0:2047];
    wire scalar = mode == 1 || mode == 2;
    wire [12:0] a_pos = scalar ? {9'b0,pos[12:9]} :
                         mode == 3 ? {4'b0,pos[8:0]} : pos;
    wire [12:0] b_pos = mode == 2 ? {4'b0,pos[8:0]} : pos;
    reg [31:0] a_word, b_word, entry0, entry1, entry0_q, entry1_q;
    reg [1:0] a_byte0, a_byte1, which0, which1, which0_q, which1_q;
    reg b_half, write_en;
    reg [31:0] write_data;
    reg [15:0] addr0, addr1;
    reg [4:0] pipe;
    wire [15:0] pair_b = b_half ? b_word[31:16] : b_word[15:0];

    always @(posedge clk) begin
        if (a_load) a[index[10:0]] <= data;
        if (b_load) b[index[10:0]] <= data;
        pipe <= rst_n ? {pipe[3:0],step} : 0;
        a_word <= a[a_pos[12:2]];
        b_word <= b[b_pos[12:2]];
        // With a scalar, both lanes use the same byte of the row vector.
        a_byte0 <= a_pos[1:0];
        a_byte1 <= {a_pos[1], !scalar || a_pos[0]};
        b_half <= b_pos[1];

        // Register both addresses and the load-port select before BRAM.
        write_en <= rst_n && table_load;
        write_data <= data;
        addr0 <= table_load ? {index,2'b0} :
                 {a_word[a_byte0*8 +: 8], pair_b[7:0]};
        addr1 <= {a_word[a_byte1*8 +: 8], pair_b[15:8]};
        if (write_en) lookup[addr0[15:2]] <= write_data;
        entry0 <= lookup[addr0[15:2]];
        entry1 <= lookup[addr1[15:2]];
        which0 <= addr0[1:0];
        which1 <= addr1[1:0];

        entry0_q <= entry0;
        entry1_q <= entry1;
        which0_q <= which0;
        which1_q <= which1;
        value[7:0] <= entry0_q[which0_q*8 +: 8];
        value[15:8] <= entry1_q[which1_q*8 +: 8];
    end
    assign valid = pipe[4];
endmodule
