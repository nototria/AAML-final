`timescale 1ns / 1ps

// Two independent byte reads. During setup port zero receives full words.
module NormByteTable #(parameter BITS=16) (
    input clk, input load, input [BITS-3:0] index, input [31:0] data,
    input [BITS-1:0] a, b, output reg [15:0] result
);
    (* ram_style="block" *) reg [31:0] table_mem [0:(1<<(BITS-2))-1];
    reg [BITS-1:0] addr0, addr1;
    reg we;
    reg [31:0] wd, r0, r1, q0, q1;
    reg [3:0] sel, sel_q;
    always @(posedge clk) begin
        we <= load;
        wd <= data;
        addr0 <= load ? {index,2'b0} : a;
        addr1 <= b;

        if (we) table_mem[addr0[BITS-1:2]] <= wd;
        r0 <= table_mem[addr0[BITS-1:2]];
        r1 <= table_mem[addr1[BITS-1:2]];
        sel <= {addr1[1:0],addr0[1:0]};

        q0 <= r0;
        q1 <= r1;
        sel_q <= sel;
        result <= {q1[sel_q[3:2]*8 +: 8],q0[sel_q[1:0]*8 +: 8]};
    end
endmodule

// Each value is the input rescaled by the reference kernel, multiplied by
// the Q31 output multiplier. Subtraction uses a negated second table.
module NormTerms (
    input clk, input load, input [8:0] index, input [31:0] data,
    input [15:0] keys, output reg [63:0] x, y
);
    (* ram_style="block" *) reg [31:0] lo [0:255];
    (* ram_style="block" *) reg [31:0] hi [0:255];
    reg [7:0] addr0, addr1;
    reg write_lo, write_hi;
    // Keep the input stage beside each table instead of sharing
    // one register across all six rescaling memories.
    (* dont_touch="yes" *) reg [31:0] wd;
    always @(posedge clk) begin
        addr0 <= load ? index[8:1] : keys[7:0];
        addr1 <= keys[15:8];
        write_lo <= load && !index[0];
        write_hi <= load && index[0];
        wd <= data;
        if (write_lo) lo[addr0] <= wd;
        if (write_hi) hi[addr0] <= wd;
        x <= {hi[addr0],lo[addr0]};
        y <= {hi[addr1],lo[addr1]};
    end
endmodule

// Seven pipeline stages, including the two stages in NormTerms. Split the
// long carry chain and preserve both TFLM rounding steps. Prepare checks
// the common output shift -18 and full INT8 activation range.
module NormAdd (
    input clk, input load, input [9:0] index, input [31:0] data,
    input signed [7:0] zero,
    input [15:0] a, b, output [15:0] value
);
    wire [63:0] lhs [0:1];
    wire [63:0] rhs [0:1];
    NormTerms left_terms(clk, load && !index[9], index[8:0], data, a, lhs[0], lhs[1]);
    NormTerms right_terms(clk, load && index[9], index[8:0], data, b, rhs[0], rhs[1]);
    genvar i;
    generate for (i=0; i<2; i=i+1) begin : lane
        reg [33:0] lo;
        reg [30:0] hi;
        reg signed [31:0] high;
        reg signed [31:0] rounded;
        reg signed [14:0] translated;
        reg [7:0] clipped;
        always @(posedge clk) begin
            lo <= {1'b0,lhs[i][31:0]} + {1'b0,rhs[i][31:0]} + 34'h040000000;
            hi <= lhs[i][62:32] + rhs[i][62:32];
            high <= {hi,lo[31]} + {29'd0,lo[33:32],1'b0};
            rounded <= high + 32'sd131072 - {31'd0,high[31]};
            translated <= {rounded[31],rounded[31:18]} + {{7{zero[7]}},zero};
            clipped <= translated > 127 ? 8'h7f :
                       translated < -128 ? 8'h80 : translated[7:0];
        end
        assign value[i*8 +: 8] = clipped;
    end endgenerate
endmodule

// Nine pipeline stages. Each centered product fits a signed 17-bit word.
// The low part of the Q31 multiplier is zero extended before multiplication.
module NormMul (
    input clk, input [31:0] multiplier, input [31:0] config_word,
    input [15:0] a, b, output [15:0] value
);
    wire signed [8:0] offset0 = {config_word[7:0]>8'h80,config_word[7:0]};
    wire signed [8:0] offset1 = {config_word[15:8]>8'h80,config_word[15:8]};
    wire signed [7:0] zero = config_word[23:16];
    wire [3:0] shift = config_word[27:24];
    wire [17:0] half = (18'd1 << shift) >> 1;
    genvar i;
    generate for (i=0; i<2; i=i+1) begin : lane
        reg signed [8:0] x, y;
        (* use_dsp="no" *) reg signed [16:0] product;
        (* use_dsp="yes" *) reg signed [33:0] low_part, high_part;
        reg signed [33:0] combined;
        reg signed [17:0] high, rounded, scaled, translated;
        reg [7:0] clipped;
        always @(posedge clk) begin
            x <= $signed(a[8*i +: 8]) + offset0;
            y <= $signed(b[8*i +: 8]) + offset1;
            product <= x * y;
            low_part <= product * $signed({1'b0,multiplier[15:0]});
            high_part <= product * $signed({1'b0,multiplier[31:16]});
            combined <= high_part + (low_part >>> 16);
            high <= combined[32:15] + {17'd0,combined[14]};
            rounded <= high + half - {17'd0,high[17]};
            scaled <= rounded >>> shift;
            translated <= scaled + {{10{zero[7]}},zero};
            clipped <= translated > 127 ? 8'h7f :
                       translated < -128 ? 8'h80 : translated[7:0];
        end
        assign value[i*8 +: 8] = clipped;
    end endgenerate
endmodule

// Reduce a 512-channel row with the exact 255 thresholds generated from
// TFLM's monotone quantized mean. Count thresholds <= sum in eight steps.
module NormMean (
    input clk, input load, input [7:0] index, input [17:0] data,
    input [8:0] tick, input accumulate, input [15:0] pair,
    output reg [7:0] value
);
    (* ram_style="block" *) reg signed [17:0] bounds [0:255];
    reg signed [17:0] sum, threshold;
    reg [7:0] lower, bit_value;
    wire [7:0] candidate = lower | bit_value;
    wire [7:0] reduced = sum >= threshold ? candidate : lower;
    wire signed [17:0] s0 = {{10{pair[7]}},pair[7:0]};
    wire signed [17:0] s1 = {{10{pair[15]}},pair[15:8]};
    always @(posedge clk) begin
        if (load) bounds[index] <= data;
        threshold <= bounds[candidate - 8'd1];
        if (tick == 0) sum <= 0;
        else if (accumulate) sum <= sum + s0 + s1;
        if (tick == 264) begin
            lower <= 0;
            bit_value <= 8'h80;
        end else if (tick[8] && !tick[0]) begin
            lower <= reduced;
            bit_value <= bit_value >> 1;
            if (bit_value[0]) value <= reduced ^ 8'h80;
        end
    end
endmodule

// Pipeline three different rows. A round produces the residual for token
// r, the variance for r-1 and the final normalized output for r-2. The
// first 256 clocks issue all 512 channels. Another 28 clocks cover both
// threshold searches, the root lookup and the affine pipeline drain.
module NpuNorm (
    input use_ffn, input [3:0] ffn_we,
    input [11:0] ffn_wr, input [31:0] ffn_data,
    input [13:0] ffn_rd, output [31:0] ffn_out,
    input clk, input rst_n,
    input param_load, input a_load, input b_load,
    input [14:0] index, input [31:0] data,
    input start, input [4:0] rows, input broadcast_a, input bank,
    input first_bank, input last_bank,
    output valid, output [15:0] value
);
    reg running;
    reg [4:0] row;
    reg [8:0] tick;
    wire [7:0] issue = tick[7:0];
    wire [7:0] mean, variance;
    reg [7:0] prev_mean, root, square_row;
    reg [7:0] res_pipe;
    reg [4:0] sq_pipe;
    reg [27:0] affine_pipe;
    wire issuing = running && !tick[8];
    wire write_row = res_pipe[7];
    assign valid = affine_pipe[27];
    // Bank boundaries are multiples of four rows, so the ring index
    // wraps naturally. The mean, square row and gain indices stay live
    // during stalls with tick held at zero. Resume both delayed stages
    // at row zero of the next bank, draining only at the end of the tensor.
    wire [4:0] last_round = last_bank ? rows + 1'b1 : rows - 1'b1;
    always @(posedge clk) begin
        res_pipe <= rst_n ? {res_pipe[6:0],issuing && row < rows} : 0;
        sq_pipe <= rst_n ? {sq_pipe[3:0],issuing && (!first_bank || row > 0) && row <= rows} : 0;
        affine_pipe <= rst_n ? {affine_pipe[26:0],issuing && (!first_bank || row >= 2)} : 0;
        if (!rst_n) begin
            running <= 0;
            row <= 0;
            tick <= 0;
        end else if (start) begin
            running <= 1;
            row <= 0;
            tick <= 0;
        end else if (running) begin
            if (tick == 283) begin
                tick <= 0;
                row <= row + 1'b1;
                if (row == last_round) running <= 0;
            end else tick <= tick + 1'b1;
        end
    end

    reg [31:0] mul0, cfg0, mul1, cfg1, zeros;

    // Register setup writes locally to limit AXI fanout. Descriptor word
    // offsets match the model's LayerNorm preparation routine.
    reg param;
    reg [14:0] addr;
    reg [31:0] wd;
    always @(posedge clk) begin
        param <= rst_n && param_load;
        addr <= index;
        wd <= data;
        if (param) case (addr)
            22400: mul0 <= wd;
            22401: cfg0 <= wd;
            22402: mul1 <= wd;
            22403: cfg1 <= wd;
            22404: zeros <= wd;
            default: ;
        endcase
    end

    (* ram_style="block" *) reg [31:0] a [0:2047], b [0:2047];
    // Replicate the four-slot ring for two independent reads. Each copy
    // fits in one 18-kibit BRAM, with no simultaneous read/write conflict.
    (* ram_style="block" *) reg [15:0] sq_mem [0:1023], affine_mem [0:1023];
    (* ram_style="block" *) reg [31:0] gamma_code [0:127], beta [0:127];
    (* ram_style="distributed" *) reg [31:0] roots [0:63], mean_rows [0:63];
    reg [31:0] word_a, word_b, gamma_word, beta_word;
    reg [15:0] x, sq_x;
    reg upper;
    wire [15:0] a_pair = upper ? word_a[31:16] : word_a[15:0];
    wire [15:0] b_pair = upper ? word_b[31:16] : word_b[15:0];
    wire [15:0] codes = upper ? gamma_word[31:16] : gamma_word[15:0];
    wire [15:0] beta_pair = upper ? beta_word[31:16] : beta_word[15:0];

    wire [15:0] added, squared, factor, scaled_x, scaled_mean, shifted;
    NormAdd add_in(clk, param && addr[14:10] == 18, addr[9:0], wd,
                   zeros[7:0], a_pair, b_pair, added);
    // Squared differences and FFN never run concurrently. Split
    // the 64 KiB table into four banks so one FFN read gathers a
    // byte from each. The next normalization reloads all parameters.
    wire [15:0] lut [0:3];
    reg [1:0] sa0,sa1,sa2,sa3;
    always @(posedge clk) begin
        sa0 <= square_row[7:6]; sa1 <= sa0; sa2 <= sa1; sa3 <= sa2;
    end
    genvar i;
    generate for (i=0; i<4; i=i+1) begin : shared
        NormByteTable #(.BITS(14)) square(
            clk, use_ffn ? ffn_we[i] : param && addr[14:12] == i,
            use_ffn ? ffn_wr : addr[11:0], use_ffn ? ffn_data : wd,
            {square_row[5:0],sq_x[7:0]},
            use_ffn ? ffn_rd : {square_row[5:0],sq_x[15:8]},
            lut[i]);
        assign ffn_out[i*8+:8] = lut[i][15:8];
    end endgenerate
    assign squared = lut[sa3];
    NormByteTable #(.BITS(13)) gamma(clk, param && addr[14:11] == 8,
                                    addr[10:0], wd, {root[6:0],codes[5:0]},
                                    {root[6:0],codes[13:8]}, factor);

    // Delay each branch to meet its partner after the table (4 cycles),
    // multiplier (9 cycles) and subtraction (7 cycles).
    reg [4*16-1:0] x_delay;
    reg [13*16-1:0] beta_delay;
    reg [7*16-1:0] scaled_delay;
    always @(posedge clk) begin
        x_delay <= {x_delay[3*16-1:0],x};
        beta_delay <= {beta_delay[12*16-1:0],beta_pair};
        scaled_delay <= {scaled_delay[6*16-1:0],scaled_x};
    end
    NormMul mul_x(clk, mul0, cfg0, x_delay[4*16-1 -: 16], factor, scaled_x);
    NormMul mul_mean(clk, mul1, cfg1, {2{prev_mean}}, factor, scaled_mean);
    NormAdd sub(clk, param && addr[14:10] == 19, addr[9:0], wd,
                zeros[15:8], beta_delay[13*16-1 -: 16], scaled_mean, shifted);
    NormAdd add_out(clk, param && addr[14:10] == 20, addr[9:0], wd,
                    zeros[23:16], scaled_delay[7*16-1 -: 16], shifted, value);

    NormMean first_mean(clk, param && addr[14:8] == 84, addr[7:0], wd[17:0],
                        tick, write_row, added, mean);
    NormMean second_mean(clk, param && addr[14:8] == 85, addr[7:0], wd[17:0],
                         tick, sq_pipe[4], squared, variance);

    wire [31:0] root_word = roots[variance[7:2]];
    wire [31:0] row_word = mean_rows[mean[7:2]];
    wire [9:0] write_index = {row[1:0],issue - 8'd8};
    always @(posedge clk) begin
        if (a_load) a[index[10:0]] <= data;
        if (b_load) b[index[10:0]] <= data;
        if (param && addr[14:7] == 172) gamma_code[addr[6:0]] <= wd;
        if (param && addr[14:7] == 173) beta[addr[6:0]] <= wd;
        if (param && addr[14:6] == 348) roots[addr[5:0]] <= wd;
        if (param && addr[14:6] == 349) mean_rows[addr[5:0]] <= wd;
        if (write_row) begin
            sq_mem[write_index] <= added;
            affine_mem[write_index] <= added;
        end
        if (tick == 264) prev_mean <= mean;
        // The first mean is ready at tick 278. Select its packed square
        // row before the next round, preserving prev_mean for the affine.
        if (tick == 282) begin
            root <= root_word[variance[1:0]*8 +: 8];
            square_row <= row_word[mean[1:0]*8 +: 8];
        end

        word_a <= a[{broadcast_a ? 4'd0 : {bank,row[2:0]},issue[7:1]}];
        word_b <= b[{{bank,row[2:0]},issue[7:1]}];
        gamma_word <= gamma_code[issue[7:1]];
        beta_word <= beta[issue[7:1]];
        upper <= issue[0];
        sq_x <= sq_mem[{row[1:0] - 2'd1,issue}];
        x <= affine_mem[{row[1:0] - 2'd2,issue}];
    end
endmodule
