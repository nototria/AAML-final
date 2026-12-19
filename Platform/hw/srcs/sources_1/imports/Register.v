module Register #(parameter sp_init = 65536) (
    input clk,
    input rst_n,

    input [4:0] rs1,
    input [4:0] rs2,

    input wr_en,
    input [4:0] rd,
    input [31:0] data_i,

    output [31:0] rd_data1_o,
    output [31:0] rd_data2_o
);
    // Keep the array reset-free so each asynchronous read can use LUT RAM.
    // Until the first write, x2 reads as the reset stack pointer and all
    // other registers read as zero. x0 never becomes valid.
    (* ram_style = "distributed" *) reg [31:0] regs [0:31];
    reg [31:0] valid;
    wire write = rst_n && wr_en && (rd != 0);

    always @(posedge clk)
        if (write)
            regs[rd] <= data_i;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            valid <= 0;
        else if (write)
            valid[rd] <= 1'b1;
    end

    // WB and ID advance together. Forward the current WB data to ID, giving
    // the register read and ID's JALR adder a full clock period.
    wire [31:0] value1 = valid[rs1] ? regs[rs1] : ((rs1 == 2) ? sp_init : 0);
    wire [31:0] value2 = valid[rs2] ? regs[rs2] : ((rs2 == 2) ? sp_init : 0);
    assign rd_data1_o = (write && (rd == rs1)) ? data_i : value1;
    assign rd_data2_o = (write && (rd == rs2)) ? data_i : value2;
endmodule
