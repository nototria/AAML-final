`timescale 1ns / 1ps

// Map a complete word each cycle. Only the first byte of the last word
// is part of the 125-token row. Padding always emits the quantized zero.
module NpuScores (
    input clk, input rst_n,
    input load, input [6:0] index, input [31:0] data,
    input read, output ready,
    output reg valid, output [31:0] value
);
    reg [31:0] transform [0:63];
    reg [31:0] probability [0:31];
    reg [31:0] score [0:31];
    reg [4:0] column, pos;
    reg [6:0] ties;
    reg signed [7:0] peak;
    reg mapped, flushing;
    reg signed [7:0] y [0:3];
    wire signed [7:0] left = y[0] > y[1] ? y[0] : y[1];
    wire signed [7:0] right = y[2] > y[3] ? y[2] : y[3];
    wire signed [7:0] best = (&pos) ? y[0] : left > right ? left : right;
    wire [2:0] count = (&pos) ? 3'd1 :
        {2'b0,y[0] == best} + {2'b0,y[1] == best} +
        {2'b0,y[2] == best} + {2'b0,y[3] == best};
    wire [31:0] result = probability[ties[6:2]];
    wire [7:0] prob = result[ties[1:0]*8 +: 8];
    wire [31:0] current = score[column];
    assign ready = !valid && !flushing;
    genvar j;
    generate for (j=0;j<4;j=j+1) begin : lane
        wire [7:0] x = data[8*j +: 8];
        wire [31:0] word = transform[x[7:2]];
        always @(posedge clk) y[j] <= word[8*x[1:0] +: 8];
        assign value[8*j +: 8] = (j == 0 || !(&column)) &&
            current[8*j +: 8] == peak ? prob : 8'h80;
    end endgenerate

    always @(posedge clk) begin
        if (load && !index[6]) transform[index[5:0]] <= data;
        if (load && index[6]) probability[index[4:0]] <= data;
        mapped <= read;
        pos <= column;
        if (!rst_n || load) begin
            column <= 0;
            valid <= 0;
            flushing <= 0;
            mapped <= 0;
        end else begin
            if (valid || read) column <= column + 1'b1;
            if (read && &column) flushing <= 1;
            if (valid && &column) valid <= 0;
            if (mapped) begin
                score[pos] <= {y[3],y[2],y[1],y[0]};
                if (pos == 0 || best > peak) begin
                    peak <= best;
                    ties <= {4'd0,count};
                end else if (best == peak) ties <= ties + {4'd0,count};
                if (&pos) begin
                    flushing <= 0;
                    valid <= 1;
                end
            end
        end
    end
endmodule
