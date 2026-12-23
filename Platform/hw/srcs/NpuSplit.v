`timescale 1ns / 1ps

// Two independent dot-product pipelines share one activation vector.
// The AXI stream supplies columns 0..123 of each tile. Ordinary CPU loads
// supply columns 124..127 via CUSTOM-0, two words per instruction.
// Retire in the original column order so the requantizer, FFN compactor
// and output DMA are identical to the full matrix path.
module NpuSplit (
    input clk, input rst_n, input launch, input start_tile,
    input load, input [6:0] load_index, input [31:0] load_data,
    input signed [8:0] x_offset,
    input valid, input first, input last,
    input [31:0] weights, input [31:0] bias,
    input set_bias, input send, input [31:0] a, input [31:0] b,
    output ack, output reg result_valid, output reg [31:0] result
);
    wire main_valid, tail_valid;
    wire [31:0] main_result, tail_result;
    NpuGemv main_i (
        .clk(clk), .rst_n(rst_n),
        .load(load), .load_index(load_index), .load_data(load_data),
        .x_offset(x_offset), .valid(valid), .weights(weights),
        .first(first), .last(last), .bias(bias),
        .result_valid(main_valid), .result(main_result)
    );

    // Hold the first bias instruction until the vector is resident.
    // The two-word serializer completes before the next CPU instruction.
    reg loaded, waiting;
    reg [31:0] tail_bias, upper;
    reg second;
    reg [6:0] pos;
    assign ack = (waiting && loaded) || second;
    always @(posedge clk) begin
        if (!rst_n || launch) begin
            loaded <= 0;
            waiting <= 0;
            second <= 0;
            pos <= 0;
        end else begin
            if (load && &load_index) loaded <= 1;
            if (set_bias) begin
                tail_bias <= a;
                waiting <= 1;
            end else if (loaded) waiting <= 0;
            // Only the cycle after a send can consume this register.
            // Keep the command decode off the 32-bit data path.
            upper <= b;
            second <= send;
            if (send || second) pos <= pos + 1'b1;
        end
    end
    NpuGemv tail_i (
        .clk(clk), .rst_n(rst_n),
        .load(load), .load_index(load_index), .load_data(load_data),
        .x_offset(x_offset), .valid(send || second), .weights(second ? upper : a),
        .first(pos == 0), .last(&pos), .bias(tail_bias),
        .result_valid(tail_valid), .result(tail_result)
    );

    // The largest invocation has 16 tiles. There is space for every
    // CPU result even if AXI stalls indefinitely. No entry is reused
    // until the next launch. Count the full 64 separately from empty.
    (* ram_style="distributed" *) reg [31:0] tails [0:63];
    reg [6:0] produced, consumed, column;
    reg drain;
    wire pop = drain && consumed != produced;
    always @(posedge clk) begin
        if (tail_valid) tails[produced[5:0]] <= tail_result;
        if (!rst_n || launch) begin
            produced <= 0;
            consumed <= 0;
            drain <= 0;
            result_valid <= 0;
        end else begin
            if (tail_valid) produced <= produced + 1'b1;
            if (start_tile) column <= 0;
            if (main_valid) begin
                column <= column + 1'b1;
                if (column == 123) drain <= 1;
            end
            if (pop) begin
                consumed <= consumed + 1'b1;
                if (&consumed[1:0]) drain <= 0;
            end
            result_valid <= main_valid || pop;
            result <= pop ? tails[consumed[5:0]] : main_result;
        end
    end
endmodule
