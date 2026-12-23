`timescale 1ns / 1ps

// Two independent byte reads. During setup port zero receives full words.
module NormByteTable #(parameter BITS=16) (
    input clk, input read_a, input read_b, input load, input [BITS-3:0] index, input [31:0] data,
    input [BITS-1:0] a, b, output reg [15:0] result
);
    (* ram_style="block" *) reg [31:0] table_mem [0:(1<<(BITS-2))-1];
    (* dont_touch="yes" *) reg [BITS-1:0] addr0, addr1;
    reg we, active0, active1;
    (* dont_touch="yes" *) reg [31:0] wd;
    reg [31:0] r0, r1, q0, q1;
    reg [3:0] sel, sel_q;
    always @(posedge clk) begin
        we <= load;
        active0 <= read_a || load;
        active1 <= read_b;
        if (load) wd <= data;
        addr0 <= load ? {index,2'b0} : a;
        addr1 <= b;

        if (active0) begin
            if (we) table_mem[addr0[BITS-1:2]] <= wd;
            r0 <= table_mem[addr0[BITS-1:2]];
        end
        if (active1) r1 <= table_mem[addr1[BITS-1:2]];
        sel <= {addr1[1:0],addr0[1:0]};

        q0 <= r0;
        q1 <= r1;
        sel_q <= sel;
        result <= {q1[sel_q[3:2]*8 +: 8],q0[sel_q[1:0]*8 +: 8]};
    end
endmodule

// The first 96 words contain six lossless tables of signed 64-bit
// terms. While DMA fills the other LUTs, reconstruct one term per
// clock in signed input order, with six setup clocks per table.
module NormExpand (
    input clk, input rst_n, input start, input load, input [31:0] data,
    output reg valid, output reg [10:0] index, output [63:0] value
);
    (* ram_style="distributed" *) reg [31:0] records [0:95];
    reg [6:0] count;
    reg [2:0] series;
    reg [8:0] pos;
    reg busy;
    // Positions -6..-1 select metadata words 10..15. Otherwise
    // the upper bits of the index select a 32-bit selector word.
    wire [3:0] offset = pos[8] ? pos[3:0] : {1'b0,pos[7:5]};
    always @(posedge clk) begin
        if (!rst_n || start) begin
            count <= 0;
            busy <= 0;
        end else if (load && count != 96) begin
            records[count] <= data;
            count <= count + 1'b1;
            if (count == 95) begin
                busy <= 1;
                pos <= -9'd6;
                series <= 0;
            end
        end else if (busy) begin
            pos <= pos + 1'b1;
            if (pos == 255) begin
                if (series == 5) busy <= 0;
                else begin
                    series <= series + 1'b1;
                    pos <= -9'd6;
                end
            end
        end
    end

    reg [31:0] word;
    reg [3:0] field;
    reg [10:0] key;
    reg active, selected, choose, emit, first;
    reg [63:0] base, d0, d1, step;
    reg [10:0] key_sel, key_q;
    always @(posedge clk) begin
        active <= rst_n && busy;
        if (busy) begin
            word <= records[{series,offset}];
            field <= offset;
            key <= {series,pos[7:0]};
        end
        if (active) case (field)
            10: base[31:0] <= word;
            11: base[63:32] <= word;
            12: d0[31:0] <= word;
            13: d0[63:32] <= word;
            14: d1[31:0] <= word;
            15: d1[63:32] <= word;
            default: ;
        endcase
        selected <= rst_n && active && !field[3];
        choose <= word[key[4:0]];
        key_sel <= key;
        emit <= rst_n && selected;
        first <= key_sel[7:0] == 0;
        key_q <= key_sel ^ 11'h080;
        step <= key_sel[7:0] == 0 ? base : choose ? d1 : d0;
    end

    // Delay the high half of the accumulator by one clock, so its
    // carry-in and the low half of the result are already registered.
    reg [32:0] low;
    reg [31:0] high, upper, low_q;
    reg clear, emit_q;
    reg [10:0] key_qq;
    always @(posedge clk) begin
        if (emit) low <= (first ? 33'b0 : {1'b0,low[31:0]}) + {1'b0,step[31:0]};
        clear <= first;
        upper <= step[63:32];
        if (emit_q) high <= (clear ? 32'b0 : high) + upper + {31'd0,low[32]};
        low_q <= low[31:0];
        key_qq <= key_q;
        index <= key_qq;
        emit_q <= rst_n && emit;
        valid <= rst_n && emit_q;
    end
    assign value = {high,low_q};
endmodule

// Each value is the input rescaled by the reference kernel, multiplied by
// the Q31 output multiplier. Subtraction uses a negated second table.
module NormTerms (
    input clk, input enable, input load, input [7:0] index, input [63:0] data,
    input [15:0] keys, output reg [63:0] x, y
);
    (* ram_style="block" *) reg [31:0] lo [0:255];
    (* ram_style="block" *) reg [31:0] hi [0:255];
    reg [7:0] addr0, addr1;
    reg write_en, active;
    reg [63:0] read_a, read_b;
    // Keep the input stage beside each table instead of sharing
    // one register across all six rescaling memories.
    (* dont_touch="yes" *) reg [63:0] wd;
    always @(posedge clk) begin
        addr0 <= load ? index : keys[7:0];
        addr1 <= keys[15:8];
        write_en <= load;
        active <= enable || load;
        if (load) wd <= data;
        if (active) begin
            if (write_en) begin
                lo[addr0] <= wd[31:0];
                hi[addr0] <= wd[63:32];
            end
            read_a <= {hi[addr0],lo[addr0]};
            read_b <= {hi[addr1],lo[addr1]};
        end
        x <= read_a;
        y <= read_b;
    end
endmodule

// Eight pipeline stages, including three stages in NormTerms. Split the
// long carry chain and preserve both TFLM rounding steps. Prepare checks
// the common output shift -18 and full INT8 activation range.
module NormAdd (
    input clk, input enable, input load, input [8:0] index, input [63:0] data,
    input signed [7:0] zero,
    input [15:0] a, b, output [15:0] value
);
    wire [63:0] lhs [0:1];
    wire [63:0] rhs [0:1];
    NormTerms left_terms(clk, enable, load && !index[8], index[7:0], data, a, lhs[0], lhs[1]);
    NormTerms right_terms(clk, enable, load && index[8], index[7:0], data, b, rhs[0], rhs[1]);
    genvar i;
    generate for (i=0; i<2; i=i+1) begin : lane
        reg [30:0] lo;
        reg [32:0] hi;
        reg signed [31:0] high;
        reg signed [13:0] rounded;
        reg signed [14:0] translated;
        reg [7:0] clipped;
        always @(posedge clk) begin
            // Split just below the rounding bit. Either a low carry or
            // an odd upper sum increments the rounded Q31 result.
            lo <= {1'b0,lhs[i][29:0]} + {1'b0,rhs[i][29:0]};
            hi <= lhs[i][62:30] + rhs[i][62:30];
            high <= hi[32:1] + {31'd0,hi[0] | lo[30]};
            // Round the retained 14 bits up on ties only for positive
            // inputs. Negative ties keep the more negative integer.
            rounded <= high[31:18] +
                       {13'd0,high[17] && (!high[31] || |high[16:0])};
            translated <= {rounded[13],rounded} + {{7{zero[7]}},zero};
            clipped <= translated > 127 ? 8'h7f :
                       translated < -128 ? 8'h80 : translated[7:0];
        end
        assign value[i*8 +: 8] = clipped;
    end endgenerate
endmodule

// Twelve pipeline stages. Each centered product fits a signed 17-bit word.
// The low part of the Q31 multiplier is zero extended before multiplication.
module NormMul (
    input clk, input [31:0] multiplier, input [31:0] config_word,
    input [15:0] a, b, output [15:0] value
);
    wire signed [8:0] offset0 = {config_word[7:0]>8'h80,config_word[7:0]};
    wire signed [8:0] offset1 = {config_word[15:8]>8'h80,config_word[15:8]};
    wire signed [7:0] zero = config_word[23:16];
    wire [3:0] shift = config_word[27:24];
    reg [17:0] half;
    reg signed [16:0] gain_lo, gain_hi;
    always @(posedge clk) begin
        half <= (18'd1 << shift) >> 1;
        gain_lo <= {1'b0,multiplier[15:0]};
        gain_hi <= {1'b0,multiplier[31:16]};
    end
    genvar i;
    generate for (i=0; i<2; i=i+1) begin : lane
        reg signed [8:0] x, y;
        (* use_dsp="yes" *) reg signed [16:0] centered, product;
        reg signed [16:0] product_q;
        (* use_dsp="yes" *) reg signed [33:0] low_part, high_part;
        reg signed [33:0] low_q, high_q;
        reg signed [33:0] combined;
        reg signed [17:0] high, rounded, scaled, translated;
        reg [7:0] clipped;
        always @(posedge clk) begin
            x <= $signed(a[8*i +: 8]) + offset0;
            y <= $signed(b[8*i +: 8]) + offset1;
            // Use the multiplier and output stages of one DSP per lane.
            // The next two DSPs share the registered centered product.
            centered <= x * y;
            product <= centered;
            product_q <= product;
            low_part <= product_q * gain_lo;
            high_part <= product_q * gain_hi;
            low_q <= low_part;
            high_q <= high_part;
            combined <= high_q + (low_q >>> 16);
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
    input rst_n, input accumulate, input [15:0] pair,
    output reg [7:0] value
);
    (* ram_style="block" *) reg signed [17:0] bounds [0:255];
    reg signed [17:0] sum, query, threshold, threshold_q, pair_sum;
    reg [7:0] pair_index;
    wire signed [17:0] new_sum = sum + pair_sum;
    reg adding;
    reg [1:0] phase;
    reg searching;
    reg [7:0] lower, bit_value;
    wire [7:0] candidate = lower | bit_value;
    wire [7:0] reduced = query >= threshold_q ? candidate : lower;
    wire signed [17:0] s0 = {{10{pair[7]}},pair[7:0]};
    wire signed [17:0] s1 = {{10{pair[15]}},pair[15:8]};
    always @(posedge clk) begin
        if (load) bounds[index] <= data;
        threshold <= bounds[candidate - 8'd1];
        threshold_q <= threshold;
        pair_sum <= s0 + s1;
        adding <= rst_n && accumulate;
        // The next row may start immediately. Keep the completed sum
        // stable for eight three-clock decisions during the next row.
        if (!adding) pair_index <= 0;
        else begin
            pair_index <= pair_index + 1'b1;
            sum <= pair_index == 0 ? pair_sum : new_sum;
        end
        if (!rst_n) searching <= 0;
        else if (adding && &pair_index) begin
            query <= new_sum;
            lower <= 0;
            bit_value <= 8'h80;
            phase <= 0;
            searching <= 1;
        end else if (searching) begin
            if (phase == 2) begin
                lower <= reduced;
                bit_value <= bit_value >> 1;
                phase <= 0;
                if (bit_value[0]) begin
                    value <= reduced ^ 8'h80;
                    searching <= 0;
                end
            end else phase <= phase + 1'b1;
        end
    end
endmodule

// Each pass starts a new 512-channel row every 256 clocks. The
// square pass trails the residual by 296 clocks, and the affine pass
// trails that by another 296. The 40 extra clocks at each boundary
// leave time for the threshold search without stopping the next row.
module NpuNorm (
    input use_ffn, input [3:0] ffn_we,
    input [11:0] ffn_wr, input [31:0] ffn_data,
    input ffn_re, input [13:0] ffn_rd, output [31:0] ffn_out,
    input clk, input rst_n,
    input param_load, input a_load, input b_load,
    input [14:0] index, input [31:0] data,
    input start, input [4:0] rows, input broadcast_a, input bank,
    input first_bank, input last_bank,
    output valid, output [15:0] value
);
    reg running;
    reg [4:0] row;
    reg [7:0] issue;
    wire [7:0] mean, variance;
    reg [7:0] next_mean, affine_mean, prev_mean, root, square_row;
    // Each pass runs for whole rows. Sample the enables once per
    // row, then apply them at the data arrival phase of each pass.
    reg res_enable, sq_enable, affine_enable;
    reg write_row, square_valid, result_valid;
    assign valid = result_valid;
    always @(posedge clk) begin
        if (!rst_n || start) begin
            res_enable <= 0;
            sq_enable <= 0;
            affine_enable <= 0;
            write_row <= 0;
            square_valid <= 0;
            result_valid <= 0;
        end else begin
            if (issue == 0) begin
                res_enable <= running && row < rows;
                sq_enable <= running && (!first_bank || row > 0) && row <= rows;
                affine_enable <= running && (!first_bank || row >= 2);
            end
            if (issue == 9) write_row <= res_enable;
            if (issue == 45) square_valid <= sq_enable;
            if (issue == 119) result_valid <= affine_enable;
        end
    end
    // Keep the phase advancing after the last input so both trailing
    // passes can drain. Retain their mean and gain keys across banks.
    wire [4:0] last_round = last_bank ? rows + 1'b1 : rows - 1'b1;
    // The last valid flag clears at issue 119. Park at 128 so GEMM
    // does not keep exercising the entire normalization pipeline.
    wire advance = running || !issue[7];
    always @(posedge clk) begin
        if (!rst_n || start) begin
            running <= rst_n && start;
            row <= 0;
            issue <= 0;
        end else begin
            if (advance) issue <= issue + 1'b1;
            if (running && &issue) begin
                row <= row + 1'b1;
                if (row == last_round) running <= 0;
            end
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
        if (param_load) begin
            addr <= index;
            wd <= data;
        end
        if (param) case (addr)
            17280: mul0 <= wd;
            17281: cfg0 <= wd;
            17282: mul1 <= wd;
            17283: cfg1 <= wd;
            17284: zeros <= wd;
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
    reg [31:0] raw_a, raw_b, raw_gamma, raw_beta;
    reg [15:0] raw_x, raw_sq;
    reg raw_upper;
    reg [15:0] x, sq_x;
    reg upper;
    wire [15:0] a_pair = upper ? word_a[31:16] : word_a[15:0];
    wire [15:0] b_pair = upper ? word_b[31:16] : word_b[15:0];
    wire [15:0] codes = upper ? gamma_word[31:16] : gamma_word[15:0];
    wire [15:0] beta_pair = upper ? beta_word[31:16] : beta_word[15:0];

    wire [15:0] added, squared, factor, scaled_x, scaled_mean, shifted;
    wire term_we;
    wire [10:0] term_key;
    wire [63:0] term_data;
    NormExpand expand(clk, rst_n, start, param, wd, term_we, term_key, term_data);
    NormAdd add_in(clk, advance, term_we && term_key[10:9] == 0, term_key[8:0], term_data,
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
            clk, advance, advance || ffn_re, use_ffn ? ffn_we[i] : param && addr[14:12] == i,
            use_ffn ? ffn_wr : addr[11:0], use_ffn ? ffn_data : wd,
            {square_row[5:0],sq_x[7:0]},
            use_ffn ? ffn_rd : {square_row[5:0],sq_x[15:8]},
            lut[i]);
        assign ffn_out[i*8+:8] = lut[i][15:8];
    end endgenerate
    assign squared = lut[sa3];
    NormByteTable #(.BITS(13)) gamma(clk, advance, advance, param && addr[14:11] == 7,
                                    addr[10:0], wd, {root[6:0],codes[5:0]},
                                    {root[6:0],codes[13:8]}, factor);

    // Delay each branch to meet its partner after the table (4 cycles),
    // multiplier (12 cycles) and subtraction (8 cycles).
    reg [4*16-1:0] x_delay;
    reg [16*16-1:0] beta_delay;
    reg [8*16-1:0] scaled_delay;
    always @(posedge clk) begin
        x_delay <= {x_delay[3*16-1:0],x};
        beta_delay <= {beta_delay[15*16-1:0],beta_pair};
        scaled_delay <= {scaled_delay[7*16-1:0],scaled_x};
    end
    NormMul mul_x(clk, mul0, cfg0, x_delay[4*16-1 -: 16], factor, scaled_x);
    NormMul mul_mean(clk, mul1, cfg1, {2{prev_mean}}, factor, scaled_mean);
    NormAdd sub(clk, advance, term_we && term_key[10:9] == 1, term_key[8:0], term_data,
                zeros[15:8], beta_delay[16*16-1 -: 16], scaled_mean, shifted);
    // The final valid pair grants permission to reuse the input bank.
    // Align the output to a 40-clock affine pipeline.
    wire [15:0] normalized;
    reg [6*16-1:0] output_delay;
    always @(posedge clk) output_delay <= {output_delay[5*16-1:0],normalized};
    assign value = output_delay[6*16-1 -: 16];
    NormAdd add_out(clk, advance, term_we && term_key[10:9] == 2, term_key[8:0], term_data,
                    zeros[23:16], scaled_delay[8*16-1 -: 16], shifted, normalized);

    NormMean first_mean(clk, param && addr[14:8] == 64, addr[7:0], wd[17:0],
                        rst_n, write_row, added, mean);
    NormMean second_mean(clk, param && addr[14:8] == 65, addr[7:0], wd[17:0],
                         rst_n, square_valid, squared, variance);

    reg [31:0] root_word, row_word;
    always @(posedge clk) begin
        root_word <= roots[variance[7:2]];
        row_word <= mean_rows[mean[7:2]];
    end
    // The four-row ring advances through the tail of each bank.
    // Restarting at a multiple of eight rows preserves all three phases.
    reg [9:0] write_index, sq_index, affine_index;
    always @(posedge clk) begin
        if (start) begin
            write_index <= -10'd10;
            sq_index <= -10'd296;
            affine_index <= -10'd592;
        end else if (advance) begin
            write_index <= write_index + 1'b1;
            sq_index <= sq_index + 1'b1;
            affine_index <= affine_index + 1'b1;
        end
    end
    always @(posedge clk) begin
        if (a_load) a[index[10:0]] <= data;
        if (b_load) b[index[10:0]] <= data;
        if (param && addr[14:7] == 132) gamma_code[addr[6:0]] <= wd;
        if (param && addr[14:7] == 133) beta[addr[6:0]] <= wd;
        if (param && addr[14:6] == 268) roots[addr[5:0]] <= wd;
        if (param && addr[14:6] == 269) mean_rows[addr[5:0]] <= wd;
        if (write_row) begin
            sq_mem[write_index] <= added;
            affine_mem[write_index] <= added;
        end
        // Select the row-dependent table keys immediately before
        // the first pair reaches each table. Keep the prior mean for
        // the affine multiplier that starts four clocks after its LUT.
        if (running && issue == 41) begin
            square_row <= row_word[mean[1:0]*8 +: 8];
            affine_mean <= next_mean;
            next_mean <= mean;
        end
        if (running && issue == 81)
            root <= root_word[variance[1:0]*8 +: 8];
        if (running && issue == 85) prev_mean <= affine_mean;

        if (advance) begin
            raw_a <= a[{broadcast_a ? 4'd0 : {bank,row[2:0]},issue[7:1]}];
            raw_b <= b[{{bank,row[2:0]},issue[7:1]}];
            raw_gamma <= gamma_code[affine_index[7:1]];
            raw_beta <= beta[affine_index[7:1]];
            raw_upper <= affine_index[0];
            raw_sq <= sq_mem[sq_index];
            raw_x <= affine_mem[affine_index];
        end
        word_a <= raw_a;
        word_b <= raw_b;
        gamma_word <= raw_gamma;
        beta_word <= raw_beta;
        upper <= raw_upper;
        sq_x <= raw_sq;
        x <= raw_x;
    end
endmodule
