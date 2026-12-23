`timescale 1ns / 1ps

// Map and reduce four scores per word. The last word contains one valid
// score. Its three padded lanes never contribute to the maximum or ties.
module NpuScores (
    input clk, input rst_n,
    input load, input [6:0] index, input [31:0] data,
    input read, output ready,
    output reg valid, output reg [31:0] value
);
    reg [31:0] transform [0:63];
    (* ram_style="distributed" *) reg [31:0] probability [0:31];
    reg [31:0] score [0:31];
    reg [4:0] column, pos0, pos1, pos2;
    reg [6:0] ties;
    reg signed [7:0] peak, output_peak;
    reg [31:0] payload;
    reg [6:0] address;
    reg loading, flushing, emitting, staged, tail, last;
    reg [4:0] incoming;
    reg signed [7:0] y [0:3], winner [0:1];
    reg [1:0] wins [0:1];
    reg [2:0] word_count;
    reg signed [7:0] word_peak;
    reg first_pair, last_pair, first_word, last_word;
    reg [31:0] current, result;
    reg [1:0] selector;
    wire [7:0] prob = result[selector*8+:8];
    assign ready = !flushing;

    genvar j;
    generate for (j=0;j<4;j=j+1) begin : lane
        wire [7:0] x = payload[8*j+:8];
        reg [31:0] word;
        reg [1:0] sel;
        always @(posedge clk) begin
            word <= transform[x[7:2]];
            sel <= x[1:0];
            y[j] <= word[sel*8+:8];
            value[8*j+:8] <= (j == 0 || !tail) && current[8*j+:8] == output_peak ?
                             prob : 8'h80;
        end
    end endgenerate

    // Both reduction levels are pipelined. The row feedback compares
    // just one signed byte and adds a count of at most four.
    generate for (j=0;j<2;j=j+1) begin : pair
        wire signed [7:0] a = y[2*j], b = y[2*j+1];
        always @(posedge clk) begin
            winner[j] <= &pos2 && j == 0 ? a : a > b ? a : b;
            wins[j] <= a == b ? 2'd2 : 2'd1;
        end
    end endgenerate
    wire left = winner[0] > winner[1];
    wire right = winner[1] > winner[0];
    always @(posedge clk) begin
        // Ignore unrelated DDR responses during the larger projections.
        if (load || read) payload <= data;
        if (load) address <= index;
        loading <= rst_n && load;
        if (loading && !address[6]) transform[address[5:0]] <= payload;
        if (loading && address[6]) probability[address[4:0]] <= payload;
        pos0 <= column;
        pos1 <= pos0;
        pos2 <= pos1;
        first_pair <= pos2 == 0;
        last_pair <= &pos2;
        first_word <= first_pair;
        last_word <= last_pair;
        word_peak <= last_pair || left ? winner[0] : winner[1];
        word_count <= last_pair ? 3'd1 : left ? {1'b0,wins[0]} :
                      right ? {1'b0,wins[1]} : wins[0] + wins[1];
        if (incoming[2]) score[pos2] <= {y[3],y[2],y[1],y[0]};

        // Read the final probability and score before the output stage.
        // Sample the final maximum beside the score RAM read. The four
        // output lanes no longer load the running maximum's feedback path.
        output_peak <= peak;
        current <= score[column];
        result <= probability[ties[6:2]];
        selector <= ties[1:0];
        tail <= &column;
        last <= tail;
        if (!rst_n || load) begin
            column <= 0;
            incoming <= 0;
            flushing <= 0;
            emitting <= 0;
            staged <= 0;
            valid <= 0;
        end else begin
            incoming <= {incoming[3:0],read};
            staged <= emitting;
            valid <= staged;
            if (read || emitting) column <= column + 1'b1;
            if (read && &column) flushing <= 1;
            if (valid && last) flushing <= 0;
            if (emitting && &column) emitting <= 0;
            if (incoming[4] && last_word) emitting <= 1;
        end
        // Incoming validity is flushed on reset and table load. The
        // first valid word initializes the row reduction independently.
        if (incoming[4]) begin
            if (first_word || word_peak > peak) begin
                peak <= word_peak;
                ties <= {4'd0,word_count};
            end else if (word_peak == peak) ties <= ties + {4'd0,word_count};
        end
    end
endmodule
