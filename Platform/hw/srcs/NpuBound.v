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
    // Use a synchronous table for the square of each signed difference.
    // Entry 256 is unreachable for differences of two signed bytes.
    (* rom_style="block" *) reg [15:0] squares [0:511];
    integer index_sq;
    initial begin
        squares[0] = 0;
        squares[256] = 0;
        for (index_sq=1;index_sq<256;index_sq=index_sq+1) begin
            squares[index_sq] = index_sq[7:0] * index_sq[7:0];
            squares[512-index_sq] = index_sq[7:0] * index_sq[7:0];
        end
    end
    reg [15:0] square;
    reg [3:0] v;
    reg [6:0] r0, r1, r2;
    reg first0, first1, first2, last0, last1, last2, last3;
    reg [3:0] tag0, tag1, tag2, tag3;
    (* ram_style="distributed" *) reg [21:0] sums [0:127];
    reg [21:0] total, prior;
    reg [7:0] in_value, in_zero;
    reg in_key, in_valid;
    reg [2:0] in_head;
    reg [5:0] in_col;
    reg [6:0] in_row;
    always @(posedge clk) begin
        in_valid <= rst_n && valid && row < 125;
        in_value <= value;
        in_zero <= zero;
        in_key <= key;
        in_head <= head;
        in_col <= col;
        in_row <= row;
        v <= rst_n ? {v[2:0],in_valid} : 4'd0;
        diff <= $signed({in_value[7],in_value}) - $signed({in_zero[7],in_zero});
        if (v[0]) square <= squares[diff[8:0]];
        {r0,r1,r2} <= {in_row,r0,r1};
        {first0,first1,first2} <= {in_col == 0,first0,first1};
        {last0,last1,last2,last3} <= {&in_col,last0,last1,last2};
        {tag0,tag1,tag2,tag3} <= {in_key,in_head,tag0,tag1,tag2};
        prior <= sums[r0];
        total <= (first1 ? 22'd0 : prior) + {6'd0,square[15:0]};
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
    reg busy, launch, lower_ok, upper_ok, equal;
    reg [43:0] limit_q;
    reg [2:0] index;
    reg [4:0] count;
    reg [43:0] threshold, product;
    reg [21:0] factor;
    wire [22:0] high_sum = {1'b0,product[43:22]} +
                           (product[0] ? {1'b0,factor} : 23'd0);
    always @(posedge clk) begin
        done <= 0;
        launch <= rst_n && start;
        limit_q <= limit;
        lower_ok <= product[21:0] <= threshold[21:0];
        upper_ok <= product[43:22] < threshold[43:22];
        equal <= product[43:22] == threshold[43:22];
        if (!rst_n) begin
            busy <= 0;
        end else if (launch) begin
            threshold <= limit_q;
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
            end else if (count == 24) begin
                mask <= {upper_ok || (equal && lower_ok),mask[7:1]};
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
