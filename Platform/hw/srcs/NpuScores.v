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
    // Compare the four lanes first. Register their maximum and tie
    // count before updating the running row result. Keep backpressure
    // asserted until the last word has passed both reduction stages.
    reg mapped, reducing, flushing;
    reg first_word, last_word;
    reg signed [7:0] word_peak;
    reg [2:0] word_count;
    reg signed [7:0] y [0:3];
    wire signed [7:0] left = y[0] > y[1] ? y[0] : y[1];
    wire signed [7:0] right = y[2] > y[3] ? y[2] : y[3];
    wire signed [7:0] best = (&pos) ? y[0] : left > right ? left : right;
    wire [2:0] left_count = y[0] == y[1] ? 3'd2 : 3'd1;
    wire [2:0] right_count = y[2] == y[3] ? 3'd2 : 3'd1;
    wire [2:0] count = (&pos) ? 3'd1 :
                       left > right ? left_count :
                       right > left ? right_count : left_count + right_count;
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
        reducing <= mapped;
        first_word <= pos == 0;
        last_word <= &pos;
        word_peak <= best;
        word_count <= count;
        pos <= column;
        if (!rst_n || load) begin
            column <= 0;
            valid <= 0;
            flushing <= 0;
            mapped <= 0;
            reducing <= 0;
        end else begin
            if (valid || read) column <= column + 1'b1;
            if (read && &column) flushing <= 1;
            if (valid && &column) valid <= 0;
            if (mapped)
                score[pos] <= {y[3],y[2],y[1],y[0]};
            if (reducing) begin
                if (first_word || word_peak > peak) begin
                    peak <= word_peak;
                    ties <= {4'd0,word_count};
                end else if (word_peak == peak) ties <= ties + {4'd0,word_count};
                if (last_word) begin
                    flushing <= 0;
                    valid <= 1;
                end
            end
        end
    end
endmodule
