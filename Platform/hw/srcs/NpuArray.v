`timescale 1ns / 1ps

// Broadcast four centered weights to 128 rows. Each DSP can multiply
// two signed activation bytes by the same signed nine-bit weight.
module NpuArray (
    input clk, input rst_n,
    input load, input [6:0] load_row, input [8:0] load_word,
    input [31:0] load_data, input [3:0] load_mask,
    input single_row, input step, input first, input last, input [8:0] k_word,
    input [31:0] weight, input [31:0] bias,
    input signed [8:0] x_offset, input signed [8:0] w_offset,
    output reg result_valid, output reg signed [31:0] result
);
    // Register the read address in each group. The matching input stage
    // takes one cycle per tile and keeps the panel mux off the RAM inputs.
    reg [31:0] weight_q;
    reg step_q, first_q, last_q;
    always @(posedge clk) begin
        step_q <= rst_n && step;
        first_q <= first;
        last_q <= last;
        weight_q <= weight;
    end

    // Center once per group of sixteen rows. Each register feeds
    // at most eight DSP input stages plus the offset correction.
    wire signed [8:0] broadcast [0:31];
    genvar group_id, lane;
    generate for (group_id=0;group_id<8;group_id=group_id+1) begin : weight_group
        for (lane=0;lane<4;lane=lane+1) begin : word
            (* dont_touch="yes" *) reg signed [8:0] centered;
            reg signed [8:0] weight_in;
            always @(posedge clk) begin
                centered <= $signed(weight_q[8*lane +: 8]) + w_offset;
                weight_in <= centered;
            end
            assign broadcast[4*group_id+lane] = weight_in;
        end
    end endgenerate
    reg [6:0] valid_pipe, first_pipe, last_pipe;
    reg [6:0] drain;
    reg shifting;
    wire capture = last_pipe[6];
    always @(posedge clk) begin
        valid_pipe <= rst_n ? {valid_pipe[5:0],step_q} : 0;
        first_pipe <= {first_pipe[5:0],step_q && first_q};
        last_pipe <= rst_n ? {last_pipe[5:0],step_q && last_q} : 0;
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
        sum4 <= {{2{broadcast[0][8]}},broadcast[0]} + {{2{broadcast[1][8]}},broadcast[1]} +
                {{2{broadcast[2][8]}},broadcast[2]} + {{2{broadcast[3][8]}},broadcast[3]};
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
    // Register the selected load source before distributing it.
    // Reads begin after the tile setup, so this leaves MAC timing intact.
    reg [6:0] row_in;
    reg [8:0] word_in;
    reg [3:0] mask_in;
    reg [31:0] data_in;
    always @(posedge clk) begin
        row_in <= load_row;
        word_in <= load_word;
        mask_in <= rst_n && load ? load_mask : 0;
        data_in <= load_data;
    end

    // Register the write data and both addresses locally for every
    // group of four RAM banks. This limits routing delay across the array.
    genvar i,j;
    wire [31:0] group_capture, group_step, group_first, group_shift;
    wire [1:0] wr_row [0:31];
    wire [8:0] wr_word [0:31], rd_word [0:31];
    wire [3:0] wr_mask [0:31];
    wire [31:0] wr_data [0:31];
    generate for (i=0;i<32;i=i+1) begin : group
        // Keep the controls local to each group of four rows.
        // A shared strobe would drive 3456 accumulator or serializer bits.
        (* dont_touch="yes" *) reg capture_q, add_q, init_q, shift_q;
        always @(posedge clk) begin
            capture_q <= rst_n && last_pipe[5];
            add_q <= rst_n && valid_pipe[4];
            init_q <= first_pipe[4];
            if (!rst_n) shift_q <= 0;
            else if (capture_q) shift_q <= 1;
            else if (single_row || drain == 127) shift_q <= 0;
        end
        assign group_capture[i] = capture_q;
        assign group_step[i] = add_q;
        assign group_first[i] = init_q;
        assign group_shift[i] = shift_q;
        (* dont_touch="yes" *) reg [1:0] row_q;
        (* dont_touch="yes" *) reg [8:0] word_q, read_q;
        (* dont_touch="yes" *) reg [3:0] mask_q;
        (* dont_touch="yes" *) reg [31:0] data_q;
        always @(posedge clk) begin
            row_q <= row_in[1:0];
            word_q <= word_in;
            read_q <= k_word;
            mask_q <= rst_n && row_in[6:2] == i ? mask_in : 0;
            data_q <= data_in;
        end
        assign wr_row[i] = row_q;
        assign wr_word[i] = word_q;
        assign rd_word[i] = read_q;
        assign wr_mask[i] = mask_q;
        assign wr_data[i] = data_q;
    end endgenerate
    generate for (i=0;i<64;i=i+1) begin : pair
        localparam G = i/2;
        (* ram_style = "block" *) reg [31:0] even [0:511], odd [0:511];
        reg [31:0] lo,hi;
        wire [8:0] addr = wr_word[G];
        wire [31:0] data = wr_data[G];
        wire [3:0] en = wr_row[G][1] == i[0] ? wr_mask[G] : 4'd0;
        integer byte_idx;
        always @(posedge clk) begin
            for (byte_idx=0;byte_idx<4;byte_idx=byte_idx+1)
                if (en[byte_idx]) begin
                    if (!wr_row[G][0])
                        even[addr][8*byte_idx+:8] <= data[8*byte_idx+:8];
                    // Also initialize the odd lane of an unpaired final row.
                    odd[addr][8*byte_idx+:8] <= data[8*byte_idx+:8];
                end
            lo <= even[rd_word[G]];
            hi <= odd[rd_word[G]];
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
                    prod <= packed_x * broadcast[(i/8)*4+j];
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
                    prod_x <= sx * broadcast[(i/8)*4+j];
                    prod_y <= sy * broadcast[(i/8)*4+j];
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
                if (group_step[G])
                    acc <= (group_first[G] ? 27'sd0 : acc) + {{9{total[17]}},total};
                if (group_capture[G]) serial <= acc;
                else if (group_shift[G]) serial <= chain[2*i+j+1];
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
    // Move the secondary product stage to the multiplier inputs.
    reg signed [31:0] acc_q, multiplier_q;
    reg signed [63:0] product;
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
        acc_q <= acc;
        multiplier_q <= multiplier;
        product <= acc_q * multiplier_q;
        high <= product[62:31] + {31'd0, product[30]};
        rounded <= high + half - ((shift != 0 && high[31]) ? 33'sd1 : 33'sd0);
        scaled <= rounded >>> shift;
        translated <= scaled + wide_offset;
        if (translated < wide_lo) value <= lo;
        else if (translated > wide_hi) value <= hi;
        else value <= translated[7:0];
    end
endmodule
