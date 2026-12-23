`timescale 1ns / 1ps

// Single-token FC. Cache one 512-byte input and accept four signed weights
// per valid clock. Each output uses 128 words, with bias on the first word.
// A gap in the input stream advances the pipeline but holds the read cursor.
(* use_dsp="no" *)
module NpuGemv (
    input clk, input rst_n,
    input load, input [6:0] load_index, input [31:0] load_data,
    input signed [8:0] x_offset,
    input valid, input [31:0] weights,
    input first, input last, input [31:0] bias,
    output reg result_valid, output reg [31:0] result
);
    (* ram_style="distributed" *) reg [31:0] vector [0:127];
    reg [6:0] cursor;
    reg [31:0] raw_x, raw_w, pending_bias;
    reg signed [8:0] offset;
    reg [7:0] valid_pipe, first_pipe;
    reg [8:0] last_pipe;
    always @(posedge clk) begin
        if (load) vector[load_index] <= load_data;
        if (valid) begin
            raw_x <= vector[first ? 7'd0 : cursor];
            raw_w <= weights;
            offset <= x_offset;
            cursor <= first ? 7'd1 : cursor + 1'b1;
            if (first) pending_bias <= bias;
        end
        valid_pipe <= rst_n ? {valid_pipe[6:0],valid} : 8'd0;
        first_pipe <= {first_pipe[6:0],first};
        last_pipe <= rst_n ? {last_pipe[7:0],valid && last} : 9'd0;
    end

    // Form each product in logic with four radix-4 digits. Only the high
    // digit is signed. All multiples fit in 12 bits even at offset -256.
    function signed [11:0] digit;
        input [1:0] bits;
        input signed [9:0] x;
        input signed [11:0] triple;
        begin
            case (bits)
                2'd0: digit = 0;
                2'd1: digit = {{2{x[9]}},x};
                2'd2: digit = {x[9],x,1'b0};
                2'd3: digit = triple;
            endcase
        end
    endfunction

    wire signed [16:0] product [0:3];
    genvar i;
    generate for (i=0;i<4;i=i+1) begin : lane
        reg signed [9:0] centered, x;
        reg [7:0] w, w_q;
        reg signed [11:0] triple, d0, d1, d2;
        reg signed [10:0] d3;
        reg signed [9:0] neg;
        reg signed [13:0] lo;
        reg signed [12:0] hi;
        reg signed [16:0] p;
        always @(posedge clk) begin
            centered <= {{2{raw_x[8*i+7]}},raw_x[8*i+:8]} + {offset[8],offset};
            w <= raw_w[8*i+:8];
            x <= centered;
            triple <= {{2{centered[9]}},centered} + {centered[9],centered,1'b0};
            neg <= -centered;
            w_q <= w;
            d0 <= digit(w_q[1:0],x,triple);
            d1 <= digit(w_q[3:2],x,triple);
            d2 <= digit(w_q[5:4],x,triple);
            case (w_q[7:6])
                2'd0: d3 <= 0;
                2'd1: d3 <= {x[9],x};
                2'd2: d3 <= {neg,1'b0};
                2'd3: d3 <= {neg[9],neg};
            endcase
            lo <= {{2{d0[11]}},d0} + {d1,2'b0};
            hi <= {d2[11],d2} + {d3,2'b0};
            p <= {{3{lo[13]}},lo} + {hi,4'b0};
        end
        assign product[i] = p;
    end endgenerate

    // 512 * 384 * 128 < 2^25. Add the full-width bias after the dot
    // product so that the accumulator feedback only spans 26 bits.
    reg signed [17:0] pair0, pair1;
    reg signed [18:0] total;
    reg signed [25:0] sum;
    reg [31:0] output_bias;
    always @(posedge clk) begin
        pair0 <= product[0] + product[1];
        pair1 <= product[2] + product[3];
        total <= pair0 + pair1;
        if (valid_pipe[7]) begin
            sum <= (first_pipe[7] ? 26'd0 : sum) + {{7{total[18]}},total};
            if (first_pipe[7]) output_bias <= pending_bias;
        end
        result_valid <= rst_n && last_pipe[8];
        result <= {{6{sum[25]}},sum} + output_bias;
    end
endmodule
