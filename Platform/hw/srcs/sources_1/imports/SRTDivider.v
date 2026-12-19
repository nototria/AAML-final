// The EX stage issues one division at a time and waits for DIV_done.
// Reuse three subtractors over sixteen radix-4 digits. Input capture,
// absolute value, multiple generation, sixteen steps, result selection
// and sign correction preserve the existing 21-cycle completion pulse.
module SRTDivider (
    input clk,
    input rst_n,
    input start,
    input wire [31:0] remainder,
    input wire [31:0] divisor,
    input wire [2:0] MUL_DIV_ctrl,
    output wire [31:0] DIV_out,
    output wire DIV_done
);
    reg [20:0] valid;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) valid <= 21'd0;
        else valid <= {valid[19:0],start};
    end

    reg [31:0] x, y, dividend, d;
    reg [33:0] triple;
    reg [31:0] partial, quotient;
    reg [31:0] magnitude, result;
    reg signed_op, want_rem, negate;

    // partial < d for a nonzero divisor. Thus partial*4 plus the next
    // two bits needs only one of 0,d,2d,3d subtracted to restore it.
    wire [33:0] trial = {partial,quotient[31:30]};
    wire [34:0] t1 = {1'b0,trial} - {3'b0,d};
    wire [34:0] t2 = {1'b0,trial} - {2'b0,d,1'b0};
    wire [34:0] t3 = {1'b0,trial} - {1'b0,triple};
    wire [1:0] digit = !t3[34] ? 2'd3 : !t2[34] ? 2'd2 :
                       !t1[34] ? 2'd1 : 2'd0;
    wire [31:0] next_partial = !t3[34] ? t3[31:0] :
                               !t2[34] ? t2[31:0] :
                               !t1[34] ? t1[31:0] : trial[31:0];

    always @(posedge clk) begin
        if (start) begin
            x <= remainder;
            y <= divisor;
            signed_op <= ~MUL_DIV_ctrl[0];
            want_rem <= MUL_DIV_ctrl[1];
        end
        if (valid[0]) begin
            dividend <= signed_op && x[31] ? -x : x;
            d <= signed_op && y[31] ? -y : y;
            // d=0 selects digit 3 every time, returning -1 and x.
            // INT_MIN / -1 wraps to INT_MIN in the 32-bit magnitude.
            negate <= signed_op && (want_rem ? x[31] :
                                     ((x[31] ^ y[31]) && (y != 0)));
        end
        if (valid[1]) begin
            triple <= {2'b0,d} + {1'b0,d,1'b0};
            partial <= 0;
            quotient <= dividend;
        end else if (|valid[17:2]) begin
            partial <= next_partial;
            quotient <= {quotient[29:0],digit};
        end
        if (valid[18]) magnitude <= want_rem ? partial : quotient;
        if (valid[19]) result <= negate ? -magnitude : magnitude;
    end

    assign DIV_out = result;
    assign DIV_done = valid[20];
endmodule
