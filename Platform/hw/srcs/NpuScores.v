`timescale 1ns / 1ps

// When diff_min == 0, only ties at the maximum survive quantized softmax.
// The CPU provides the composed score transform and the exact reference
// probability for each possible number of ties. Padding is never a candidate.
module NpuScores (
    input clk, input rst_n,
    input load, input [6:0] index, input [31:0] data,
    input read, output ready,
    output reg valid, output [7:0] value
);
    reg [31:0] transform [0:63];
    reg [31:0] probability [0:31];
    reg signed [7:0] score [0:127];
    reg [6:0] column, ties;
    reg signed [7:0] peak;
    reg [23:0] pending;

    assign ready = !valid && column[1:0] == 0;
    wire [7:0] x = ready ? data[7:0] : pending[7:0];
    wire [31:0] mapped = transform[x[7:2]];
    wire signed [7:0] y = mapped[8*x[1:0] +: 8];
    wire [31:0] result = probability[ties[6:2]];
    assign value = column < 125 && score[column] == peak ?
                   result[ties[1:0]*8 +: 8] : 8'h80;
    always @(posedge clk) begin
        if (load && !index[6]) transform[index[5:0]] <= data;
        if (load && index[6]) probability[index[4:0]] <= data;
        if (!rst_n || load) begin
            column <= 0;
            valid <= 0;
        end else if (valid) begin
            column <= column + 1'b1;
            if (&column) valid <= 0;
        end else if (read || !ready) begin
            pending <= ready ? data[31:8] : {8'b0,pending[23:8]};
            score[column] <= y;
            if (column == 0 || (column < 125 && y > peak)) begin
                peak <= y;
                ties <= 1;
            end else if (column < 125 && y == peak) ties <= ties + 1'b1;
            column <= column + 1'b1;
            if (&column) valid <= 1;
        end
    end
endmodule
