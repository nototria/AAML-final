// Instruction buffer FIFO. DEPTH is its visible capacity.
module IB_queue #(
    parameter DATASIZE = 32,
    parameter DEPTH = 16,
    parameter CNT_WIDTH = $clog2(DEPTH+1)
) (
    input clk_i,
    input rst_n,
    input [DATASIZE-1:0] data_i,
    input push_i,
    input pop_i,
    input flush_i,

    output [CNT_WIDTH-1:0] count_o,
    output is_full,
    output is_empty,
    output [DATASIZE-1:0] data_o
);

localparam PTR_WIDTH = $clog2(DEPTH+1);
reg [PTR_WIDTH-1:0] wr_ptr, rd_ptr;
reg [CNT_WIDTH-1:0] count;

// One spare entry keeps wr_ptr outside the live range even when full.
// A rejected push can overwrite that spare entry. A flush discards all
// entries by resetting the pointers and count. Neither pop nor flush
// needs to reach the distributed RAM write enable.
(* ram_style = "distributed" *) reg [DATASIZE-1:0] ram_q [0:DEPTH];
always @(posedge clk_i)
    if (push_i)
        ram_q[wr_ptr] <= data_i;

assign count_o = count;
assign is_empty = (count == 0);
assign is_full = (count == DEPTH);
assign data_o = is_empty ? {DATASIZE{1'b0}} : ram_q[rd_ptr];

wire push = push_i && (!is_full || pop_i);
wire pop = pop_i && !is_empty;
always @(posedge clk_i or negedge rst_n) begin
    if (!rst_n) begin
        wr_ptr <= 0;
        rd_ptr <= 0;
        count <= 0;
    end else if (flush_i) begin
        wr_ptr <= 0;
        rd_ptr <= 0;
        count <= 0;
    end else begin
        if (push)
            wr_ptr <= (wr_ptr == DEPTH) ? 0 : wr_ptr + 1'b1;
        if (pop)
            rd_ptr <= (rd_ptr == DEPTH) ? 0 : rd_ptr + 1'b1;
        case ({push, pop})
            2'b10: count <= count + 1'b1;
            2'b01: count <= count - 1'b1;
            default: count <= count;
        endcase
    end
end
endmodule
