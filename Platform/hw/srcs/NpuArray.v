`timescale 1ns / 1ps

// A weight pair is shared by all activation rows. The registered reduction
// chain drains one output column while the next column is being accumulated.
module NpuArray (
    input clk, input rst_n,
    input load, input [6:0] load_row, input [8:0] load_word,
    input [31:0] load_data,
    input step, input first, input last, input [8:0] k_word, input upper,
    input [15:0] weight, input [31:0] bias,
    input signed [8:0] x_offset, input signed [8:0] w_offset,
    output reg result_valid, output signed [31:0] result
);
    // A 512 x 36 simple dual-port RAM holds four signed 9-bit activations.
    // Center once during the load, sharing the adders across all 128 rows.
    reg load_q;
    reg [6:0] row_q;
    reg [8:0] word_q;
    reg [35:0] centered;
    integer b;
    always @(posedge clk) begin
        load_q <= rst_n && load;
        row_q <= load_row;
        word_q <= load_word;
        for (b = 0; b < 4; b = b + 1)
            centered[9*b +: 9] <= $signed(load_data[8*b +: 8]) + x_offset;
    end

    reg [4:0] valid_pipe, first_pipe, last_pipe;
    reg upper_q;
    reg signed [8:0] centered0, centered1, w0, w1;
    reg [31:0] bias1, bias2, bias3, bias4;
    reg [6:0] drain;
    wire capture = last_pipe[4];
    always @(posedge clk) begin
        valid_pipe <= {valid_pipe[3:0], step};
        first_pipe <= {first_pipe[3:0], step && first};
        last_pipe <= {last_pipe[3:0], step && last};
        if (!rst_n) begin
            valid_pipe <= 0;
            first_pipe <= 0;
            last_pipe <= 0;
        end
        upper_q <= upper;
        centered0 <= $signed(weight[7:0]) + w_offset;
        centered1 <= $signed(weight[15:8]) + w_offset;
        w0 <= centered0;
        w1 <= centered1;
        bias1 <= bias;
        bias2 <= bias1;
        bias3 <= bias2;
        bias4 <= bias3;
        drain <= capture ? 0 : drain + 1'b1;
        if (!rst_n) result_valid <= 0;
        else if (capture) result_valid <= 1;
        else if (drain == 127) result_valid <= 0;
    end

    wire [31:0] chain [0:128];
    assign chain[128] = 0;
    assign result = chain[0];
    genvar i;
    generate for (i = 0; i < 128; i = i+1) begin : lane
        (* ram_style = "block" *) reg [35:0] activation [0:511];
        reg [35:0] word;
        reg signed [8:0] x0, x1;
        (* use_dsp = "yes" *) reg signed [17:0] product0;
        wire signed [17:0] product1;
        // 192 DSP multipliers leave room for requantization and the CPU.
        if (i % 2 == 0) begin : dsp
            (* use_dsp = "yes" *) reg signed [17:0] product;
            always @(posedge clk) product <= x1 * w1;
            assign product1 = product;
        end else begin : fabric
            (* use_dsp = "no" *) reg signed [17:0] product;
            always @(posedge clk) product <= x1 * w1;
            assign product1 = product;
        end

        // |pair| <= 2 * 255 * 255, which fits signed 18 bits.
        reg signed [17:0] pair;
        reg signed [31:0] acc, serial;
        assign chain[i] = serial;
        always @(posedge clk) begin
            if (load_q && row_q == i) activation[word_q] <= centered;
            word <= activation[k_word];
            x0 <= upper_q ? word[26:18] : word[8:0];
            x1 <= upper_q ? word[35:27] : word[17:9];
            product0 <= x0 * w0;
            pair <= product0 + product1;
            if (valid_pipe[3])
                acc <= (first_pipe[3] ? $signed(bias4) : acc) + {{14{pair[17]}}, pair};
            if (capture) serial <= acc;
            else if (result_valid) serial <= chain[i+1];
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
