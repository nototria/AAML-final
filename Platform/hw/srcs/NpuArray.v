`timescale 1ns / 1ps

// Broadcast four centered weights to 128 rows. Each DSP multiplies
// two unsigned activations by the same signed nine-bit weight.
module NpuArray (
    input clk, input rst_n,
    input load, input [6:0] load_row, input [8:0] load_word,
    input [31:0] load_data, input [3:0] load_mask,
    input single_row, input scan, input step, input first, input last, input [8:0] k_word,
    input [31:0] weight, input [31:0] bias,
    input signed [8:0] x_offset, input signed [8:0] w_offset,
    output reg result_valid, output reg signed [31:0] result
);

    // Each level of the tree forwards commands to smaller regions of the
    // array. The RAMs write four clocks after load. The first MAC reads
    // its word on the same pipeline stage, after all earlier writes.
    reg [6:0] row_in;
    reg [8:0] word_in, read_in;
    reg [3:0] mask_in;
    reg [31:0] data_in, weight_q;
    reg signed [8:0] weight_offset;
    reg [9:0] first_only;
    reg [12:0] valid_pipe, first_pipe, last_pipe;
    always @(posedge clk) begin
        // A stalled command must not toggle every copy in the tree.
        if (load) begin
            row_in <= load_row;
            word_in <= load_word;
            data_in <= load_data;
        end
        mask_in <= rst_n && load ? load_mask : 0;
        if (step) begin
            read_in <= k_word;
            weight_q <= weight;
            weight_offset <= w_offset;
        end
        first_only <= {first_only[8:0],single_row && !scan};
        valid_pipe <= rst_n ? {valid_pipe[11:0],step} : 0;
        first_pipe <= {first_pipe[11:0],first};
        last_pipe <= rst_n ? {last_pipe[11:0],step && last} : 0;
    end
    genvar i, j, k, lane;

    wire [3:0] wr_even [0:63], wr_odd [0:63];
    wire [8:0] wr_word [0:31], rd_word [0:31];
    wire [31:0] wr_data [0:31];
    wire [7:0] region_capture, region_step, region_first;
    wire [7:0] region_shift, region_relay, start_shift;
    assign start_shift[0] = 0;
    wire [31:0] read_enable, dsp_input, dsp_mul, dsp_out;
    wire signed [8:0] broadcast [0:127], fabric_weight [0:127];
    generate for (i=0;i<4;i=i+1) begin : quadrant
        (* dont_touch="yes" *) reg [4:0] row_q;
        (* dont_touch="yes" *) reg [8:0] word_q, read_q;
        (* dont_touch="yes" *) reg [3:0] mask_q;
        (* dont_touch="yes" *) reg [31:0] data_q, raw_weight;
        (* dont_touch="yes" *) reg signed [8:0] w_off;
        (* dont_touch="yes" *) reg capture_q, add_q, init_q;
        always @(posedge clk) begin
            if (row_in[6:5] == i && |mask_in) begin
                row_q <= row_in[4:0];
                word_q <= word_in;
                data_q <= data_in;
            end
            mask_q <= row_in[6:5] == i ? mask_in : 4'd0;
            if (i == 0 || !first_only[0]) begin
                read_q <= read_in;
                raw_weight <= weight_q;
                w_off <= weight_offset;
            end
            add_q <= valid_pipe[8] && (i == 0 || !first_only[8]);
            init_q <= first_pipe[8];
            capture_q <= last_pipe[9] && (i == 0 || !first_only[9]);
        end
        for (j=0;j<2;j=j+1) begin : region
            (* dont_touch="yes" *) reg [3:0] row_r;
            (* dont_touch="yes" *) reg [8:0] word_r, read_r;
            (* dont_touch="yes" *) reg [3:0] mask_r;
            (* dont_touch="yes" *) reg [31:0] data_r;
            (* dont_touch="yes" *) reg capture_r, add_r, init_r, head_only;
            wire signed [8:0] local_weight [0:3];
            always @(posedge clk) begin
                if (row_q[4] == j[0] && |mask_q) begin
                    row_r <= row_q[3:0];
                    word_r <= word_q;
                    data_r <= data_q;
                end
                read_r <= read_q;
                mask_r <= row_q[4] == j[0] ? mask_q : 4'd0;
                add_r <= add_q;
                init_r <= init_q;
                capture_r <= capture_q;
                head_only <= first_only[1];
            end
            // Shift only the sixteen rows being drained. After 15 local
            // shifts the head forwards the next segment, which begins its
            // own drain at that instant. Scan uses all eight heads at once.
            localparam S = 2*i+j;
            reg [3:0] count;
            reg active, passed;
            wire advance = active && count == 14;
            always @(posedge clk) begin
                if (capture_r) begin
                    count <= 0;
                    active <= scan || (S == 0 && !single_row);
                    passed <= 0;
                end else if (active) begin
                    count <= count + 1'b1;
                    if (advance) begin
                        active <= 0;
                        passed <= 1;
                    end
                end else if (start_shift[S] && !passed) active <= 1;
            end
            if (S < 7) assign start_shift[S+1] = advance;
            assign region_shift[S] = active;
            assign region_relay[S] = passed;
            for (lane=0;lane<4;lane=lane+1) begin : word
                (* dont_touch="yes" *) reg signed [8:0] centered, relay;
                always @(posedge clk) begin
                    centered <= $signed(raw_weight[8*lane+:8]) + w_off;
                    relay <= centered;
                end
                assign local_weight[lane] = relay;
            end
            assign region_capture[2*i+j] = capture_r;
            assign region_step[2*i+j] = add_r;
            assign region_first[2*i+j] = init_r;
            for (k=0;k<4;k=k+1) begin : group
                localparam G = i*8 + j*4 + k;
                (* dont_touch="yes" *) reg [8:0] word_g, read_g;
                (* dont_touch="yes" *) reg [31:0] data_g;
                (* dont_touch="yes" *) reg read_en;
                // Align the BRAM and DSP register enables locally. Only
                // the first group needs operands on a single-row command.
                (* dont_touch="yes" *) reg en4, en5, en6, en7;
                assign read_enable[G] = read_en;
                assign dsp_input[G] = en5;
                assign dsp_mul[G] = en6;
                assign dsp_out[G] = en7;
                always @(posedge clk) begin
                    if (row_r[3:2] == k && |mask_r) begin
                        word_g <= word_r;
                        data_g <= data_r;
                    end
                    if (G == 0 || !head_only) read_g <= read_r;
                    read_en <= valid_pipe[2] && (G == 0 || !head_only);
                    en4 <= read_en;
                    en5 <= en4;
                    en6 <= en5;
                    en7 <= en6;
                end
                // Decode each RAM byte enable alongside the address.
                // Even rows also seed the paired odd row for odd lengths.
                for (lane=0;lane<2;lane=lane+1) begin : select_pair
                    (* dont_touch="yes" *) reg [3:0] seed, both;
                    wire selected = row_r[3:1] == {k[1:0],lane[0]};
                    always @(posedge clk) begin
                        seed <= selected && !row_r[0] ? mask_r : 4'd0;
                        both <= selected ? mask_r : 4'd0;
                    end
                    assign wr_even[2*G+lane] = seed;
                    assign wr_odd[2*G+lane] = both;
                end
                assign wr_word[G] = word_g;
                assign rd_word[G] = read_g;
                assign wr_data[G] = data_g;
                for (lane=0;lane<4;lane=lane+1) begin : weight
                    // The memory output register, packing and DSP input
                    // stage are balanced by three local weight registers.
                    (* dont_touch="yes" *) reg signed [8:0] w4, w5;
                    reg signed [8:0] w6;
                    always @(posedge clk) begin
                        if (read_en) w4 <= local_weight[lane];
                        if (en4) w5 <= w4;
                        if (en5) w6 <= w5;
                    end
                    assign broadcast[4*G+lane] = w6;
                    assign fabric_weight[4*G+lane] = w5;
                end
            end
        end
    end endgenerate

    wire capture = last_pipe[12];
    reg [6:0] drain;
    reg shifting;
    always @(posedge clk) begin
        drain <= capture ? 0 : drain + 1'b1;
        if (!rst_n || scan) shifting <= 0;
        else if (capture) shifting <= 1;
        else if (single_row || drain == 127) shifting <= 0;
    end

    // Bias arrives one cycle after the corresponding MAC command.
    // Its delay includes bubbles in the weight stream.
    reg [10*32-1:0] delayed_bias;
    reg signed [9:0] sum01, sum23;
    reg signed [10:0] sum4, sum4_q;
    reg signed [8:0] x_zero;
    // All rows store x + 128. The common correction is zero for the
    // FFN projection, where the activation zero point is -128.
    reg signed [19:0] product, correction;
    reg signed [31:0] base, base_q, common_bias;
    always @(posedge clk) begin
        delayed_bias <= {delayed_bias[9*32-1:0],bias};
        sum01 <= broadcast[0] + broadcast[1];
        sum23 <= broadcast[2] + broadcast[3];
        sum4 <= sum01 + sum23;
        x_zero <= x_offset;
        product <= sum4 * x_zero;
        sum4_q <= sum4;
        correction <= product - {{2{sum4_q[10]}},sum4_q,7'd0};
        if (valid_pipe[10])
            base <= (first_pipe[10] ? $signed(delayed_bias[10*32-1 -: 32]) : base)
                    + {{12{correction[19]}},correction};
        base_q <= base;
        if (capture) common_bias <= base_q;
    end
    wire signed [27:0] chain [0:128];
    assign chain[128] = 0;

    // Each 64-channel attention dot product takes 16 clocks. During a
    // trial pass tap the serial chain every 16 rows to visit every dot
    // before the next column is captured. The three padding columns
    // leave enough clocks to finish the extrema before reading them.
    reg [6:0] scan_col;
    reg [3:0] scan_row, send_index;
    reg collecting, sending, first_col;
    always @(posedge clk) begin
        if (!rst_n || !scan) begin
            scan_col <= 0;
            collecting <= 0;
            sending <= 0;
        end else if (capture) begin
            scan_col <= scan_col + 1'b1;
            first_col <= scan_col == 0;
            collecting <= scan_col < 125;
            scan_row <= 0;
            sending <= &scan_col;
            send_index <= 0;
        end else begin
            scan_row <= scan_row + 1'b1;
            if (&scan_row) collecting <= 0;
            send_index <= send_index + 1'b1;
            if (&send_index) sending <= 0;
        end
    end

    // No bias is present in Q*K. The fully corrected dot is bounded by
    // 64*255*255 < 2^22, so the low 23 bits give its exact signed value.
    wire signed [22:0] minimum [0:7], maximum [0:7];
    generate for (k=0;k<8;k=k+1) begin : extrema
        reg signed [22:0] dot, small_dot, large_dot;
        reg fresh, sample_valid;
        always @(posedge clk) begin
            if (collecting) dot <= chain[16*k][22:0] + common_bias[22:0];
            fresh <= first_col && scan_row == 0;
            sample_valid <= collecting && (k < 7 || scan_row < 13);
            if (sample_valid) begin
                if (fresh || dot < small_dot) small_dot <= dot;
                if (fresh || dot > large_dot) large_dot <= dot;
            end
        end
        assign minimum[k] = small_dot;
        assign maximum[k] = large_dot;
    end endgenerate
    reg signed [22:0] lower_q, upper_q;
    reg send_max, send_q;
    always @(posedge clk) begin
        lower_q <= minimum[send_index[2:0]];
        upper_q <= maximum[send_index[2:0]];
        send_max <= send_index[3];
        send_q <= rst_n && sending;
        result_valid <= rst_n && (shifting || send_q);
        if (send_q)
            result <= send_max ? {{9{upper_q[22]}},upper_q} : {{9{lower_q[22]}},lower_q};
        else if (shifting) result <= {{4{chain[0][27]}},chain[0]} + common_bias;
    end

    // Share the only nontrivial multiple across eight base-4 digits.
    function signed [10:0] digit;
        input [1:0] index;
        input signed [8:0] w;
        input signed [10:0] triple;
        begin
            case (index)
                2'd0: digit = 0;
                2'd1: digit = {{2{w[8]}},w};
                2'd2: digit = {w[8],w,1'b0};
                2'd3: digit = triple;
            endcase
        end
    endfunction

    generate for (i=0;i<64;i=i+1) begin : pair
        localparam G = i/2;
        (* ram_style = "block" *) reg [31:0] even [0:511], odd [0:511];
        reg [31:0] lo,hi,lo_q,hi_q;
        wire [8:0] addr = wr_word[G];
        wire [31:0] data = wr_data[G];
        integer byte_idx;
        always @(posedge clk) begin
            for (byte_idx=0;byte_idx<4;byte_idx=byte_idx+1) begin
                // Store x + 128 in both rows so the path from
                // the BRAM output to the DSP only concatenates bits.
                if (wr_even[i][byte_idx])
                    even[addr][8*byte_idx+:8] <= data[8*byte_idx+:8] ^ 8'h80;
                // Also initialize the odd lane of an unpaired final row.
                if (wr_odd[i][byte_idx])
                    odd[addr][8*byte_idx+:8] <= data[8*byte_idx+:8] ^ 8'h80;
            end
            if (read_enable[G]) begin
                lo <= even[rd_word[G]];
                hi <= odd[rd_word[G]];
            end
            lo_q <= lo;
            hi_q <= hi;
        end
        wire signed [16:0] p [0:7];
        for (j=0;j<4;j=j+1) begin : mul
            wire [7:0] x = lo_q[8*j +: 8];
            wire [7:0] y = hi_q[8*j +: 8];
            if (i < 55) begin : dsp
                // DSP48E1 sees a signed 25-bit input. The upper lane
                // therefore needs +256*w for y >= 128 as well as the
                // borrow from a negative low product. Both corrections
                // fit in one addition, including w = +255 and -255.
                reg signed [24:0] packed_x;
                (* use_dsp="yes" *) reg signed [33:0] prod, prod_q;
                reg signed [16:0] px, py;
                reg signed [8:0] upper, upper_q;
                reg high, was_zero, multiply;
                wire zero_pair = !(|{x,y});
                always @(posedge clk) begin
                    // The first zero seeds the product register. Following
                    // zero pairs hold it, independently in each channel.
                    if (dsp_input[G]) begin
                        packed_x <= {y,9'b0,x};
                        high <= y[7];
                        multiply <= !zero_pair || !was_zero;
                    end
                    if (!rst_n) was_zero <= 0;
                    else if (dsp_input[G]) was_zero <= zero_pair;
                    if (dsp_mul[G]) begin
                        if (multiply) prod <= packed_x * broadcast[G*4+j];
                        upper <= high ? broadcast[G*4+j] : 9'd0;
                    end
                    if (dsp_out[G]) begin
                        prod_q <= prod;
                        upper_q <= upper;
                    end
                    px <= prod_q[16:0];
                    py <= prod_q[33:17] + {upper_q,7'd0,prod_q[16]};
                end
                assign p[j] = px;
                assign p[j+4] = py;
            end else begin : fabric

                // Four two-bit digits shorten each fabric multiplier.
                reg [7:0] sx, sy;
                (* dont_touch="yes" *) reg signed [8:0] wx, wy;
                wire signed [8:0] w = fabric_weight[G*4+j];
                reg signed [10:0] triple;
                (* use_dsp="no" *) reg signed [10:0] x0, x1, x2, x3;
                (* use_dsp="no" *) reg signed [10:0] y0, y1, y2, y3;
                reg signed [12:0] xl, xh, yl, yh;
                reg signed [16:0] px;
                reg signed [16:0] py;
                always @(posedge clk) begin
                    wx <= w;
                    wy <= w;
                    triple <= {{2{w[8]}},w} + {w[8],w,1'b0};
                    sx <= x;
                    sy <= y;
                    x0 <= digit(sx[1:0],wx,triple);
                    x1 <= digit(sx[3:2],wx,triple);
                    x2 <= digit(sx[5:4],wx,triple);
                    x3 <= digit(sx[7:6],wx,triple);
                    y0 <= digit(sy[1:0],wy,triple);
                    y1 <= digit(sy[3:2],wy,triple);
                    y2 <= digit(sy[5:4],wy,triple);
                    y3 <= digit(sy[7:6],wy,triple);
                    xl <= {{2{x0[10]}},x0} + {x1,2'b0};
                    xh <= {{2{x2[10]}},x2} + {x3,2'b0};
                    yl <= {{2{y0[10]}},y0} + {y1,2'b0};
                    yh <= {{2{y2[10]}},y2} + {y3,2'b0};
                    px <= {{4{xl[12]}},xl} + {xh,4'd0};
                    py <= {{4{yl[12]}},yl} + {yh,4'd0};
                end
                assign p[j] = px;
                assign p[j+4] = py;
            end
        end
        for (j=0;j<2;j=j+1) begin : row
            // Each enable drives one 28-bit row. Keep the final copy
            // beside its accumulator and serial register.
            (* dont_touch="yes" *) reg save_row, add_row, init_row, shift_row;
            localparam R = 2*i+j;
            // Independently skip empty four-feature words for each
            // token. Always initialize the first sum, even for zero.
            wire [31:0] features = j == 0 ? lo_q : hi_q;
            reg [4:0] live;
            always @(posedge clk) begin
                live <= {live[3:0],|features};
                save_row <= region_capture[i/8];
                shift_row <= region_shift[i/8];
                add_row <= region_step[i/8] && (region_first[i/8] || live[4]);
                init_row <= region_first[i/8];
            end
            // |dot| <= 255 * 255 * 2048 < 2^27.
            reg signed [17:0] a,b;
            reg signed [18:0] total;
            reg signed [27:0] acc, serial;
            assign chain[2*i+j] = serial;
            always @(posedge clk) begin
                a <= p[4*j] + p[4*j+1];
                b <= p[4*j+2] + p[4*j+3];
                total <= a + b;
                if (add_row)
                    acc <= (init_row ? 28'sd0 : acc) + {{9{total[18]}},total};
            end
            if (R % 16 == 0 && R < 112) begin : head
                (* dont_touch="yes" *) reg relay_row;
                always @(posedge clk) begin
                    relay_row <= region_relay[i/8];
                    if (save_row) serial <= acc;
                    else if (relay_row) serial <= chain[R+16];
                    else if (shift_row) serial <= chain[R+1];
                end
            end else if (R % 16 == 15) begin : tail
                // No following element needs to cross a segment boundary.
                always @(posedge clk)
                    if (save_row) serial <= acc;
            end else begin : body
                always @(posedge clk) begin
                    if (save_row) serial <= acc;
                    else if (shift_row) serial <= chain[R+1];
                end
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

    // Split the signed Q31 product into four 16-bit limb multiplies.
    // Only bits 62:30 are needed. Carry bits from the lower limbs are
    // retained until bit 30 has been extracted for the first rounding.
    reg [12:0] pipe;
    reg signed [31:0] acc_q, multiplier_q;
    wire signed [16:0] al = {1'b0,acc_q[15:0]};
    wire signed [16:0] bl = {1'b0,multiplier_q[15:0]};
    wire signed [15:0] ah = acc_q[31:16];
    wire signed [15:0] bh = multiplier_q[31:16];
    (* use_dsp="yes" *) reg signed [33:0] ll, lh, hl, hh;
    reg signed [33:0] ll_q, lh_q, hl_q, hh_q;
    reg signed [33:0] cross_sum, center;
    reg signed [31:0] upper0, upper1, upper2;
    reg [15:0] lower;
    reg [1:0] middle;
    reg signed [31:0] high;
    reg signed [32:0] positive, negative;
    reg signed [32:0] nudge, extended, rounded, partial, scaled;
    reg signed [9:0] translated;
    reg too_high, too_low;
    // Both nudges depend only on shift. Each bit fits a single LUT.
    // For negative values use half - 1, with zero when shift is zero.
    wire [32:0] half, below_half;
    genvar n;
    generate for (n=0;n<33;n=n+1) begin : rounding_mask
        localparam [5:0] limit = n[5:0] + 6'd1;
        assign half[n] = {1'b0,shift} == limit;
        assign below_half[n] = {1'b0,shift} > limit;
    end endgenerate
    assign out_valid = pipe[12];
    always @(posedge clk) begin
        pipe <= rst_n ? {pipe[11:0],valid} : 0;
        acc_q <= acc;
        multiplier_q <= multiplier;
        ll <= al * bl;
        lh <= al * bh;
        hl <= ah * bl;
        hh <= ah * bh;
        ll_q <= ll;
        lh_q <= lh;
        hl_q <= hl;
        hh_q <= hh;
        cross_sum <= lh_q + hl_q;
        upper0 <= hh_q[31:0];
        lower <= ll_q[31:16];
        center <= cross_sum + {18'd0,lower};
        upper1 <= upper0;
        upper2 <= upper1 + {{14{center[33]}},center[33:16]};
        middle <= center[15:14];
        high <= {upper2[30:0],middle[1]} + {31'd0,middle[0]};
        positive <= half;
        negative <= below_half;
        nudge <= high[31] ? negative : positive;
        extended <= {high[31],high};
        rounded <= extended + nudge;
        partial <= rounded >>> shift[1:0];
        scaled <= partial >>> {shift[4:2],2'b00};
        // Beyond [-256,255] an INT8 offset cannot return to range.
        too_high <= !scaled[32] && |scaled[31:8];
        too_low <= scaled[32] && !(&scaled[31:8]);
        translated <= $signed(scaled[8:0]) + $signed({{2{offset[7]}},offset});
        if (too_low || !too_high && translated < $signed({{2{lo[7]}},lo})) value <= lo;
        else if (too_high || translated > $signed({{2{hi[7]}},hi})) value <= hi;
        else value <= translated[7:0];
    end
endmodule
