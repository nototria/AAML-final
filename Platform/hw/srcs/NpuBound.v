// Cauchy-Schwarz certificate for the 125x64 attention heads. For every
// query-key pair, dot^2 <= max_row(sum Q^2) * max_row(sum K^2), where Q,K
// are the centered bytes. Compare that product with the exact integer
// threshold supplied by the graph planner before deciding to skip a head.
module NpuBound (
    input wire clk, rst_n,
    input wire valid, key,
    input wire [2:0] head,
    input wire [6:0] row,
    input wire [5:0] col,
    input wire [7:0] value, zero,
    input wire start,
    input wire [43:0] limit,
    output reg done,
    output reg [7:0] mask
);
    // Byte differences are in [-255,255]. Even the largest sum of
    // 64 squares (4161600) fits in 22 bits.
    reg signed [8:0] diff;
    (* use_dsp="no" *) reg signed [17:0] square;
    reg [3:0] v;
    reg [6:0] r0, r1, r2;
    reg first0, first1, first2, last0, last1, last2, last3;
    reg [3:0] tag0, tag1, tag2, tag3;
    (* ram_style="distributed" *) reg [21:0] sums [0:127];
    reg [21:0] total;
    always @(posedge clk) begin
        v <= rst_n ? {v[2:0],valid && row < 125} : 4'd0;
        diff <= $signed({value[7],value}) - $signed({zero[7],zero});
        square <= diff * diff;
        {r0,r1,r2} <= {row,r0,r1};
        {first0,first1,first2} <= {col == 0,first0,first1};
        {last0,last1,last2,last3} <= {&col,last0,last1,last2};
        {tag0,tag1,tag2,tag3} <= {key,head,tag0,tag1,tag2};
        total <= (first1 ? 22'd0 : sums[r1]) + {6'd0,square[15:0]};
        if (v[2]) sums[r2] <= total;
    end

    // The quantizer emits complete columns, so each row sum is ready
    // long before its next channel arrives. Reduce only the last column.
    reg [21:0] peak, final_sum;
    (* ram_style="distributed" *) reg [21:0] norms [0:15];
    always @(posedge clk) begin
        if (v[2] && last2) begin
            final_sum <= r2 == 0 || total > peak ? total : peak;
            if (r2 == 0 || total > peak) peak <= total;
        end
        if (v[3] && last3) norms[tag3] <= final_sum;
    end

    // One comparison per head, well outside the GEMM data path. A serial
    // multiply keeps the narrow accumulator in fabric and needs no DSP.
    reg busy;
    reg [2:0] index;
    reg [4:0] count;
    reg [43:0] threshold, product;
    reg [21:0] factor;
    wire [22:0] high_sum = {1'b0,product[43:22]} +
                           (product[0] ? {1'b0,factor} : 23'd0);
    always @(posedge clk) begin
        done <= 0;
        if (!rst_n) begin
            busy <= 0;
        end else if (start) begin
            threshold <= limit;
            index <= 0;
            count <= 0;
            busy <= 1;
        end else if (busy) begin
            count <= count + 1'b1;
            if (count == 0) begin
                product <= {22'd0,norms[{1'b0,index}]};
                factor <= norms[{1'b1,index}];
            end else if (count <= 22) begin
                product <= {high_sum,product[21:1]};
            end else begin
                mask <= {product <= threshold,mask[7:1]};
                index <= index + 1'b1;
                count <= 0;
                if (&index) begin
                    busy <= 0;
                    done <= 1;
                end
            end
        end
    end
endmodule
