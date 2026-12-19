`timescale 1ns / 1ps

// Broadcast four centered weights to 128 rows. Each DSP can multiply
// two signed activation bytes by the same signed nine-bit weight.
module NpuArray (
    input clk, input rst_n,
    input load, input [6:0] load_row, input [8:0] load_word,
    input [31:0] load_data,
    input single_row, input step, input first, input last, input [8:0] k_word,
    input [31:0] weight, input [31:0] bias,
    input signed [8:0] x_offset, input signed [8:0] w_offset,
    output reg result_valid, output reg signed [31:0] result
);
    reg load_q;
    reg [6:0] row_q;
    reg [8:0] word_q;
    reg [31:0] data_q;
    reg signed [8:0] centered [0:3], w [0:3];
    reg [6:0] valid_pipe, first_pipe, last_pipe;
    reg [6:0] drain;
    reg shifting;
    wire capture = last_pipe[6];
    integer b;
    always @(posedge clk) begin
        load_q <= rst_n && load;
        row_q <= load_row;
        word_q <= load_word;
        data_q <= load_data;
        for (b=0;b<4;b=b+1) begin
            centered[b] <= $signed(weight[8*b +: 8]) + w_offset;
            w[b] <= centered[b];
        end
        valid_pipe <= rst_n ? {valid_pipe[5:0],step} : 0;
        first_pipe <= {first_pipe[5:0],step && first};
        last_pipe <= rst_n ? {last_pipe[5:0],step && last} : 0;
        drain <= capture ? 0 : drain + 1'b1;
        if (!rst_n) shifting <= 0;
        else if (capture) shifting <= 1;
        else if (single_row || drain == 127) shifting <= 0;
        result_valid <= rst_n && shifting;
    end

    // Compensate for the input offset once per column after serialization.
    // The center and correction pipelines advance even on AXI bubbles.
    reg signed [10:0] sum4;
    reg signed [19:0] correction;
    reg signed [31:0] base, base_q, base_qq, common_bias;
    reg [31:0] bias1, bias2, bias3, bias4;
    always @(posedge clk) begin
        bias1 <= bias;
        bias2 <= bias1;
        bias3 <= bias2;
        bias4 <= bias3;
        sum4 <= {{2{w[0][8]}},w[0]} + {{2{w[1][8]}},w[1]} +
                {{2{w[2][8]}},w[2]} + {{2{w[3][8]}},w[3]};
        correction <= sum4 * x_offset;
        if (valid_pipe[3])
            base <= (first_pipe[3] ? $signed(bias4) : base) + {{12{correction[19]}},correction};
        base_q <= base;
        base_qq <= base_q;
        if (capture) common_bias <= base_qq;
    end

    wire signed [26:0] chain [0:128];
    assign chain[128] = 0;
    always @(posedge clk) result <= {{5{chain[0][26]}},chain[0]} + common_bias;
    genvar i,j;
    generate for (i=0;i<64;i=i+1) begin : pair
        (* ram_style = "block" *) reg [31:0] even [0:511], odd [0:511];
        reg [31:0] lo,hi;
        always @(posedge clk) begin
            if (load_q && row_q == 2*i)   even[word_q] <= data_q;
            // Rows arrive in order. Seed the other half as well so
            // that a final unpaired row has a defined packed operand.
            if (load_q && row_q[6:1] == i) odd[word_q] <= data_q;
            lo <= even[k_word];
            hi <= odd[k_word];
        end
        wire signed [15:0] p [0:7];
        for (j=0;j<4;j=j+1) begin : mul
            wire signed [7:0] x = lo[8*j +: 8];
            wire signed [7:0] y = hi[8*j +: 8];
            if (i < 55) begin : dsp
                // (y * 65536 + x) * w. Each signed product fits in
                // 16 bits. A negative low product borrows from the high.
                reg signed [24:0] packed_x;
                (* use_dsp="yes" *) reg signed [33:0] prod;
                reg signed [15:0] px, py;
                always @(posedge clk) begin
                    packed_x <= {y[7],y,16'd0} + {{17{x[7]}},x};
                    prod <= packed_x * w[j];
                    px <= prod[15:0];
                    py <= prod[31:16] + {15'b0,prod[15]};
                end
                assign p[j] = px;
                assign p[j+4] = py;
            end else begin : fabric
                reg signed [7:0] sx,sy;
                (* use_dsp="no" *) reg signed [15:0] prod_x,prod_y;
                reg signed [15:0] px,py;
                always @(posedge clk) begin
                    sx <= x;
                    sy <= y;
                    prod_x <= sx * w[j];
                    prod_y <= sy * w[j];
                    px <= prod_x;
                    py <= prod_y;
                end
                assign p[j] = px;
                assign p[j+4] = py;
            end
        end
        for (j=0;j<2;j=j+1) begin : row
            // |dot| <= 128 * 255 * 2048 < 2^26.
            reg signed [16:0] a,b;
            reg signed [17:0] total;
            reg signed [26:0] acc, serial;
            assign chain[2*i+j] = serial;
            always @(posedge clk) begin
                a <= p[4*j] + p[4*j+1];
                b <= p[4*j+2] + p[4*j+3];
                total <= a + b;
                if (valid_pipe[5])
                    acc <= (first_pipe[5] ? 27'sd0 : acc) + {{9{total[17]}},total};
                if (capture) serial <= acc;
                else if (shifting) serial <= chain[2*i+j+1];
            end
        end
    end endgenerate
endmodule

// TFLM double rounding. The high multiply rounds ties toward +infinity,
// then the power-of-two division rounds ties away from zero.
module NpuRequant (
    input clk, input rst_n,
    input valid, input signed [31:0] acc, input signed [31:0] multiplier,
    input [4:0] shift, input signed [7:0] offset,
    input signed [7:0] lo, input signed [7:0] hi,
    output out_valid, output reg [7:0] value
);
    reg [6:0] pipe;
    reg signed [63:0] product, product_q;
    reg signed [31:0] high;
    reg signed [32:0] scaled;
    reg signed [32:0] rounded, translated;
    wire signed [32:0] half = (33'sd1 << shift) >>> 1;
    wire signed [32:0] wide_offset = {{25{offset[7]}}, offset};
    wire signed [32:0] wide_lo = {{25{lo[7]}}, lo};
    wire signed [32:0] wide_hi = {{25{hi[7]}}, hi};
    assign out_valid = pipe[6];
    always @(posedge clk) begin
        pipe <= rst_n ? {pipe[5:0], valid} : 0;
        product <= acc * multiplier;
        product_q <= product;
        high <= product_q[62:31] + {31'd0, product_q[30]};
        rounded <= high + half - ((shift != 0 && high[31]) ? 33'sd1 : 33'sd0);
        scaled <= rounded >>> shift;
        translated <= scaled + wide_offset;
        if (translated < wide_lo) value <= lo;
        else if (translated > wide_hi) value <= hi;
        else value <= translated[7:0];
    end
endmodule
