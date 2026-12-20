`timescale 1ns / 1ps

module CPU(
    input         clk,
(* mark_debug = "true" *)    input         rst_n,

    //---------------------------------------------------
    // I-Cache Bus (256-bit)
    //---------------------------------------------------
    input         ibus_rm_rdy,
    input         ibus_rm_success,
    input         ibus_rm_complete,
    input [255:0] ibus_rm_data,
    output        ibus_req_rm,
    output [31:0] ibus_rm_addr,

    //---------------------------------------------------
    // D-Cache Bus (256-bit)
    //---------------------------------------------------
    output [31:0]  dbus_rm_addr,
    input          dbus_rm_rdy,
    input  [255:0] dbus_rm_data,
    input          dbus_rm_success,
    input          dbus_rm_complete,
    output         dbus_rm_vld,
    
    input          dbus_wm_rdy,
    output [255:0] dbus_wm_data,
    output         dbus_wm_vld,
    input          dbus_wm_success,
    input          dbus_wm_complete,

    //---------------------------------------------------
    // MMIO AXI4-Lite Interface
    //---------------------------------------------------
    output        m_axi_lite_awvalid,
    input         m_axi_lite_awready,
    output [31:0] m_axi_lite_awaddr,
    output        m_axi_lite_wvalid,
    input         m_axi_lite_wready,
    output [31:0] m_axi_lite_wdata,
    output [ 3:0] m_axi_lite_wstrb,
    input         m_axi_lite_bvalid,
    output        m_axi_lite_bready,
    input  [ 1:0] m_axi_lite_bresp,
    output        m_axi_lite_arvalid,
    input         m_axi_lite_arready,
    output [31:0] m_axi_lite_araddr,
    input         m_axi_lite_rvalid,
    output        m_axi_lite_rready,
    input  [31:0] m_axi_lite_rdata,
    input  [ 1:0] m_axi_lite_rresp,

    //---------------------------------------------------
    // NPU Interface
    //---------------------------------------------------
    output [31:0] npu_rs1,
    output [31:0] npu_rs2,
    input  [31:0] npu_out,
    output        npu_start,
    input         npu_done,
    output [3:0]  npu_funct3,
    output [31:0] npu_funct7
);

    // A single in-flight instruction. Splitting the RAM reads, ALU operations
    // and result selection eliminates forwarding, prediction and rollback.
    localparam [5:0]
        INIT=0, FETCH=1, PICK=2, DECODE=3, EXEC=4, RETIRE=5,
        I_REQ=6, I_WAIT=7, I_FILL=8, I_CLEAR=9, CFU_WAIT=10,
        D_READ=11, D_TAG=12, D_CHECK=13, D_ACCESS=14, D_ALIGN=15, D_EXT=16,
        D_RREQ=17, D_RWAIT=18, D_FILL=19, D_WREQ=20, D_WWAIT=21,
        D_CLEAN=22, D_DROP=23, D_ZERO=24, D_NEXT=25, IO_REQ=26, IO_WAIT=27,
        M_START=28, M_STEP=29, M_END=30, M_SIGN=31;
    localparam [6:0]
        LOAD=7'h03, CUSTOM=7'h0b, MISC=7'h0f, OP_IMM=7'h13, AUIPC=7'h17,
        STORE=7'h23, OP=7'h33, LUI=7'h37, BRANCH=7'h63, JALR=7'h67,
        JAL=7'h6f, SYSTEM=7'h73;
    (* fsm_encoding = "one_hot" *) reg [5:0] state;
    reg [31:0] pc, pc4;
    reg [8:0] scan;

    // 16 KiB, direct mapped, 32 bytes per line. Fill into the same RAM
    // that serves all hits. A miss retries the normal synchronous lookup.
    (* ram_style = "block" *) reg [255:0] ilines [0:511];
    // Only the 128 MiB DRAM window can fill the I-cache. Its upper
    // five bits are fixed, leaving 13 tag bits and one valid bit.
    (* ram_style = "block" *) reg [13:0] itags [0:511];
    reg [255:0] iline;
    reg [13:0] itag;
    wire [31:0] boot_word;
    // Read the sequential successor in RETIRE, with no speculative
    // external requests. A taken branch retries the read at its target.
    wire [31:0] fetch_addr = state == RETIRE ? pc4 : pc;
    BootROM rom(.clk(clk), .addr(fetch_addr), .dout(boot_word));
    // Decode the word in parallel with the cache read so that only
    // a one-hot selection follows either block RAM.
    function [31:0] line_word;
        input [255:0] line;
        input [7:0] select_word;
        integer word;
        begin
            line_word = 0;
            for (word=0; word<8; word=word+1)
                line_word = line_word | ({32{select_word[word]}} & line[word*32+:32]);
        end
    endfunction
    reg [7:0] iword, dword;
    reg is_boot, is_dram;
    reg [255:0] ifill;
    reg walk;
    // FENCE RW,RW hands data to a noncoherent bus master. This walk
    // never touches executable memory. FENCE.I also drops I-cache tags.
    reg data_only;
    wire flush_i = state == INIT || state == I_CLEAR ||
                   (state == D_NEXT && !data_only);
    // Mix the code region into the set so routines separated by a
    // multiple of 64 KiB are less likely to evict each other. The tag
    // carries the region information. A fence visits every set.
    wire [8:0] iset = fetch_addr[13:5] ^ {fetch_addr[18:16],fetch_addr[24:19]};
    wire [8:0] iindex = flush_i ? scan : iset;
    always @(posedge clk) begin
        is_boot <= fetch_addr[31:12] == 0;
        is_dram <= fetch_addr[31:27] == 5'b01100;
        iword <= (fetch_addr[31:12] == 0) ? 8'd0 : (8'd1 << fetch_addr[4:2]);
        // RETIRE prefetches the sequential successor. Keep the result
        // through a load, multiply or NPU wait until PICK consumes it.
        if (state == FETCH || state == RETIRE) begin
            iline <= ilines[iset];
            itag <= itags[iindex];
        end
        if (state == I_FILL) ilines[iset] <= ifill;
        if (flush_i || state == I_FILL)
            itags[iindex] <= {state == I_FILL,pc[26:14]};
    end
    assign ibus_req_rm = state == I_REQ && ibus_rm_rdy;
    assign ibus_rm_addr = {pc[31:5],5'b0};

    reg [31:0] inst;
    // Compare three tag bits per LUT directly after the RAM. Finish
    // the hit decision during DECODE, before any instruction executes.
    reg [4:0] tag_match;
    wire hit = is_boot || &tag_match;
    wire [6:0] op = inst[6:0];
    wire [2:0] func = inst[14:12];
    wire [4:0] rd = inst[11:7];
    wire [31:0] csr_val;
    CSR counter(.clk(clk), .rst_n(rst_n), .csr_rd_addr_i(inst[31:20]),
                .csr_rd_data_o(csr_val));

    (* ram_style = "distributed" *) reg [31:0] regs [0:31];
    wire [31:0] src1 = regs[inst[19:15]];
    wire [31:0] src2 = regs[inst[24:20]];
    reg wb_en;
    reg [31:0] wb_data;
    wire init_reg = state == INIT && scan[8:5] == 0;
    wire [4:0] wr_idx = init_reg ? scan[4:0] : rd;
    always @(posedge clk)
        if (init_reg || (wb_en && rd != 0))
            regs[wr_idx] <= init_reg ? (scan[4:0] == 2 ? 32'd65536 : 32'd0) : wb_data;

    wire [31:0] imm_i = {{20{inst[31]}},inst[31:20]};
    wire [31:0] imm_u = {inst[31:12],12'b0};
    wire [31:0] imm_b = {{20{inst[31]}},inst[7],inst[30:25],inst[11:8],1'b0};
    wire [31:0] imm_j = {{12{inst[31]}},inst[19:12],inst[20],inst[30:21],1'b0};
    wire [31:0] imm_s = {{20{inst[31]}},inst[31:25],inst[11:7]};
    wire base_fn = inst[31:25] == 0;
    wire alt_fn = inst[31:25] == 7'h20;
    wire op_legal = base_fn || (alt_fn && (func == 0 || func == 5));
    wire imm_legal = func == 1 ? base_fn : func != 5 || base_fn || alt_fn;
    reg [31:0] lhs, rhs, a, b;
    reg [31:0] sum, sub, special, bitwise_result;
    reg [31:0] shift_l;
    reg signed [32:0] shift_r;
    wire [4:0] upper_shift = {rhs[4:3],3'b0};
    reg eq, lt, ltu, slt, sltu;
    reg [2:0] f;
    reg arithmetic, subtract;
    reg alu, muldiv, branch, jump, load, store, cbo, fence_i, fence_d, custom, other_wb;
    wire take = (f[2] ? (f[1] ? ltu : lt) : eq) ^ f[0];
    wire redirect = jump || (branch && take);
    // Decode the result selectors during EXEC, in parallel with the
    // adders and the first three barrel shifter stages. Only the high
    // shift bits and one-hot selection remain in RETIRE.
    reg use_sum, use_sub, use_left, use_right, use_bitwise, use_special;
    wire signed [32:0] shifted_r = shift_r >>> upper_shift;
    wire [31:0] retired =
        ({32{jump}}        & pc4) |
        ({32{use_sum}}     & sum) |
        ({32{use_sub}}     & sub) |
        ({32{use_left}}    & (shift_l << upper_shift)) |
        ({32{use_right}}   & shifted_r[31:0]) |
        ({32{use_bitwise}} & bitwise_result) |
        ({32{use_special}} & special) |
        {31'b0, slt || sltu};

    // RV32M uses one partial product or one quotient bit per iteration.
    // Signs are handled separately, including the signed overflow and
    // zero-divisor cases. No DSP blocks compete with the NPU.
    reg [63:0] partial;
    reg [31:0] factor, magnitude;
    reg [4:0] step;
    reg negate, mul_low_zero, plus_one, plus_high;
    wire a_neg = a[31] && (f == 1 || f == 2 || f == 4 || f == 6);
    wire b_neg = b[31] && (f == 1 || f == 4 || f == 6);
    wire [32:0] product_sum = {1'b0,partial[63:32]} + (partial[0] ? {1'b0,factor} : 33'd0);
    // Negating a high multiply word requires adding one only when
    // the low word is zero. Accumulate that test one product bit per
    // step, then register both carries for parallel 16-bit adders.
    wire [31:0] selected = (f == 0 || f == 4 || f == 5) ? partial[31:0] : partial[63:32];
    wire carry_in = negate && (f[2] || mul_low_zero);
    wire [31:0] corrected = {magnitude[31:16] + {15'b0,plus_high},
                             magnitude[15:0] + {15'b0,plus_one}};
    wire [32:0] trial = {1'b0,partial[62:31]} - {1'b0,factor};

    // Isolate the NPU interface from the shared instruction and
    // operand nets. Hold each command from EXEC through completion.
    reg start;
    reg [31:0] command_a, command_b;
    reg [6:0] command_f7;
    reg [2:0] command_f3;
    always @(posedge clk) begin
        if (state == EXEC && custom) begin
            command_a <= a;
            command_b <= b;
            command_f7 <= inst[31:25];
            command_f3 <= f;
        end
    end
    assign npu_start = start;
    assign npu_funct3 = {1'b0,command_f3};
    assign npu_funct7 = {25'b0,command_f7};
    assign npu_rs1 = command_a;
    assign npu_rs2 = command_b;

    // Each unaligned memory operation becomes one or two word accesses.
    // The full address of an evicted line and its data remain stable until
    // write completion. Refill starts only after a successful eviction.
    reg [31:2] addr;
    reg [1:0] offset;
    reg [7:0] mask;
    reg [63:0] payload;
    reg second;
    wire [7:0] width_mask = f[1] ? 8'h0f : (f[0] ? 8'h03 : 8'h01);
    wire [31:0] store_word = payload[31:0];
    wire cacheable = addr[31:29] >= 3;
    // Spread equal offsets in different buffers across cache sets.
    // The tag retains the region, so XOR recovers the original line
    // for a writeback even during a full-cache walk.
    function [8:0] data_set;
        input [8:0] index;
        input [8:0] region;
        data_set = index ^ {region[1:0],region[8:2]};
    endfunction
    wire [8:0] dset = data_set(addr[13:5],addr[22:14]);
    wire [8:0] dindex = walk ? scan : dset;
    (* ram_style = "block" *) reg [255:0] dlines [0:511];
    (* ram_style = "block" *) reg [19:0] dtags [0:511];
    reg [19:0] dtag;
    reg [255:0] dline, dfill, victim;
    reg [31:0] victim_addr, read_word, low, high, aligned;
    wire [63:0] load_pair = {high,low};
    reg tag_valid, tag_equal, dirty, word_load;
    wire matched = tag_valid && tag_equal;
    wire [2:0] cbo_func = inst[22:20];
    wire dstore = state == D_ACCESS && store;
    wire dalloc = state == D_FILL || state == D_ZERO;
    wire dclear = state == INIT || state == D_DROP || state == D_NEXT;
    wire [8:0] dslot = state == INIT ? scan : dindex;
    wire [255:0] write_line = (state == D_FILL) ? dfill :
                             (state == D_ZERO) ? 256'd0 : {8{store_word}};
    integer k;
    always @(posedge clk) begin
        // Every tag check, including a fence walk, follows D_READ.
        if (state == D_READ) begin
            dtag <= dtags[dslot];
            dword <= 8'd1 << addr[4:2];
            dline <= dlines[dindex];
        end
        for (k=0; k<32; k=k+1)
            if (dalloc || (dstore && addr[4:2] == k[4:2] && mask[k%4]))
                dlines[dset][k*8+:8] <= write_line[k*8+:8];
        if (dclear || dalloc || dstore || state == D_CLEAN)
            dtags[dslot] <= {!dclear,dstore || state == D_ZERO,addr[31:14]};
    end
    assign dbus_rm_addr = (state == D_WREQ || state == D_WWAIT) ?
                          victim_addr : {addr[31:5],5'b0};
    assign dbus_rm_vld = state == D_RREQ && dbus_rm_rdy;
    assign dbus_wm_vld = state == D_WREQ && dbus_wm_rdy;
    assign dbus_wm_data = victim;

    wire io_ready, io_done;
    wire [31:0] io_data;
    wire [1:0] io_error;
    // The stock AXI-Lite bridge always drives all four strobes. Match
    // the original LSU by driving zero on unselected MMIO byte lanes.
    wire [31:0] io_write = store_word & {{8{mask[3]}}, {8{mask[2]}},
                                        {8{mask[1]}}, {8{mask[0]}}};
    cpu_axiLite_bridge io (
        .aclk(clk), .aresetn(rst_n),
        .req_rd_mm(state == IO_REQ && io_ready && !store),
        .req_wr_mm(state == IO_REQ && io_ready && store),
        .mm_addr_i({addr,2'b0}), .mm_data_i(io_write),
        .mm_data_out(io_data), .mm_exception(io_error), .mm_rdy(io_ready), .mm_vld(io_done),
        .m_axi_lite_awvalid (m_axi_lite_awvalid),
        .m_axi_lite_awready (m_axi_lite_awready),
        .m_axi_lite_awaddr  (m_axi_lite_awaddr),
        .m_axi_lite_wvalid  (m_axi_lite_wvalid),
        .m_axi_lite_wready  (m_axi_lite_wready),
        .m_axi_lite_wdata   (m_axi_lite_wdata),
        .m_axi_lite_wstrb   (m_axi_lite_wstrb),
        .m_axi_lite_bvalid  (m_axi_lite_bvalid),
        .m_axi_lite_bready  (m_axi_lite_bready),
        .m_axi_lite_bresp   (m_axi_lite_bresp),
        .m_axi_lite_arvalid (m_axi_lite_arvalid),
        .m_axi_lite_arready (m_axi_lite_arready),
        .m_axi_lite_araddr  (m_axi_lite_araddr),
        .m_axi_lite_rvalid  (m_axi_lite_rvalid),
        .m_axi_lite_rready  (m_axi_lite_rready),
        .m_axi_lite_rdata   (m_axi_lite_rdata),
        .m_axi_lite_rresp   (m_axi_lite_rresp)
    );

    // Datapath registers are written before use. Reset only control state
    // and scrub tags and architectural registers before the first fetch.
    always @(posedge clk) begin
        if (state == PICK) begin
            inst <= ({32{is_boot}} & boot_word) | line_word(iline,iword);
            tag_match[0] <= itag[2:0] == pc[16:14];
            tag_match[1] <= itag[5:3] == pc[19:17];
            tag_match[2] <= itag[8:6] == pc[22:20];
            tag_match[3] <= itag[11:9] == pc[25:23];
            tag_match[4] <= is_dram && itag[13] && itag[12] == pc[26];
        end
        if (state == DECODE) begin
            a <= src1;
            b <= src2;
            lhs <= op == AUIPC || op == BRANCH || op == JAL ? pc : src1;
            case (op)
                OP:     rhs <= src2;
                AUIPC:  rhs <= imm_u;
                BRANCH: rhs <= imm_b;
                JAL:    rhs <= imm_j;
                STORE:  rhs <= imm_s;
                MISC:   rhs <= 0;
                default:rhs <= imm_i;
            endcase
            f <= func;
            arithmetic <= inst[30];
            subtract <= inst[30] && op == OP;
            alu <= (op == OP_IMM && imm_legal) || (op == OP && op_legal);
            muldiv <= op == OP && inst[31:25] == 1;
            branch <= op == BRANCH && func[2:1] != 1;
            jump <= op == JAL || (op == JALR && func == 0);
            load <= op == LOAD && (func <= 2 || func[2:1] == 2);
            store <= op == STORE && func <= 2;
            cbo <= op == MISC && func == 2 && inst[31:23] == 0;
            fence_i <= op == MISC && func == 1;
            data_only <= inst == 32'h0330000f;
            fence_d <= op == MISC && func == 0;
            custom <= op == CUSTOM;
            other_wb <= op == AUIPC || op == LUI || (op == SYSTEM && func == 2);
        end
        if (state == EXEC) begin
            pc4 <= pc + 4;
            sum <= lhs + rhs;
            sub <= lhs - rhs;
            special <= op == LUI ? imm_u : csr_val;
            eq <= a == b;
            lt <= $signed(a) < $signed(b);
            ltu <= a < b;
            slt <= alu && f == 2 && $signed(lhs) < $signed(rhs);
            sltu <= alu && f == 3 && lhs < rhs;
            shift_l <= lhs << rhs[2:0];
            // An extra sign bit lets both right shifts use the same logic.
            shift_r <= $signed({arithmetic && lhs[31],lhs}) >>> rhs[2:0];
            use_sum <= op == AUIPC || (alu && f == 0 && !subtract);
            use_sub <= alu && f == 0 && subtract;
            use_left <= alu && f == 1;
            use_right <= alu && f == 5;
            use_bitwise <= alu && (f == 4 || f == 6 || f == 7);
            use_special <= other_wb && op != AUIPC;
            case (f)
                4: bitwise_result <= lhs ^ rhs;
                6: bitwise_result <= lhs | rhs;
                default: bitwise_result <= lhs & rhs;
            endcase
        end
        if (state == RETIRE) begin
            addr <= sum[31:2];
            offset <= sum[1:0];
            word_load <= load && f == 2 && sum[1:0] == 0;
            mask <= width_mask << sum[1:0];
            payload <= {32'b0,b} << {sum[1:0],3'b0};
            second <= 0;
        end else if ((state == D_ACCESS || (state == IO_WAIT && io_done)) && |mask[7:4]) begin
            addr <= addr + 1;
            mask <= {4'b0,mask[7:4]};
            payload <= {32'b0,payload[63:32]};
            second <= 1;
        end
        if (state == I_WAIT) ifill <= ibus_rm_data;
        if (state == D_RWAIT) dfill <= dbus_rm_data;
        if (state == D_TAG) begin
            dirty <= dtag[19] && dtag[18];
            tag_valid <= dtag[19];
            tag_equal <= dtag[17:0] == addr[31:14];
            victim_addr <= {dtag[17:0],data_set(dindex,dtag[8:0]),5'b0};
            victim <= dline;
            read_word <= line_word(dline,dword);
        end
        if (state == D_ACCESS || state == IO_WAIT) begin
            if (second) high <= state == IO_WAIT ? io_data : read_word;
            else low <= state == IO_WAIT ? io_data : read_word;
        end
        if (state == D_ALIGN)
            aligned <= load_pair[{1'b0,offset,3'b0}+:32];
        if (state == M_START) begin
            partial <= {32'd0,a_neg ? -a : a};
            factor <= b_neg ? -b : b;
            negate <= f == 6 ? a_neg : (a_neg ^ b_neg) && (f != 4 || b != 0);
            mul_low_zero <= 1;
            step <= 0;
        end
        if (state == M_STEP) begin
            step <= step + 1;
            mul_low_zero <= mul_low_zero && !product_sum[0];
            if (f[2])
                partial <= {trial[32] ? partial[62:31] : trial[31:0], partial[30:0], !trial[32]};
            else
                partial <= {product_sum,partial[31:1]};
        end
        if (state == M_END) begin
            magnitude <= selected ^ {32{negate}};
            plus_one <= carry_in;
            plus_high <= carry_in && selected[15:0] == 0;
        end
    end

    // Only wb_en commits data. Keep the datapath independent of the
    // asynchronous control reset and select a source in each write state.
    always @(posedge clk) begin
        case (state)
            RETIRE:   wb_data <= retired;
            CFU_WAIT: wb_data <= npu_out;
            M_SIGN:   wb_data <= corrected;
            D_CHECK:  wb_data <= read_word;
            default: begin
                case (f)
                    0: wb_data <= {{24{aligned[7]}},aligned[7:0]};
                    1: wb_data <= {{16{aligned[15]}},aligned[15:0]};
                    4: wb_data <= {24'd0,aligned[7:0]};
                    5: wb_data <= {16'd0,aligned[15:0]};
                    default: wb_data <= aligned;
                endcase
            end
        endcase
    end

    // The state and scan registers drive block RAM addresses and write
    // enables. Reset them on a clock edge, then invalidate all cache tags.
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= INIT;
            scan <= 0;
            pc <= 0;
            start <= 0;
            wb_en <= 0;
            walk <= 0;
        end else begin
            start <= 0;
            wb_en <= 0;
            case (state)
                INIT, I_CLEAR: begin
                    scan <= scan + 1;
                    if (&scan) state <= FETCH;
                end
                FETCH: state <= PICK;
                PICK: state <= DECODE;
                DECODE: begin
                    if (hit) state <= EXEC;
                    else if (is_dram) state <= I_REQ;
                end
                I_REQ: if (ibus_rm_rdy) state <= I_WAIT;
                I_WAIT: if (ibus_rm_complete) state <= ibus_rm_success ? I_FILL : I_REQ;
                I_FILL: state <= FETCH;
                EXEC: state <= RETIRE;
                RETIRE: begin
                    pc <= redirect ? {sum[31:2],2'b0} : pc4;
                    wb_en <= alu || other_wb || jump;
                    if (muldiv) state <= M_START;
                    else if (custom) begin
                        state <= CFU_WAIT;
                        start <= 1;
                    end else if (fence_i || data_only) begin
                        walk <= 1;
                        state <= D_READ;
                    end else if (fence_d) state <= I_CLEAR;
                    else if (load || store || cbo) state <= D_READ;
                    else state <= redirect ? FETCH : PICK;
                end
                CFU_WAIT: if (npu_done) begin
                    wb_en <= 1;
                    state <= PICK;
                end
                M_START: state <= M_STEP;
                M_STEP: if (&step) state <= M_END;
                M_END: state <= M_SIGN;
                M_SIGN: begin
                    wb_en <= 1;
                    state <= PICK;
                end
                IO_REQ: if (io_ready) state <= IO_WAIT;
                D_READ: begin
                    if (walk || cacheable) state <= D_TAG;
                    else state <= cbo ? FETCH : IO_REQ;
                end
                D_TAG: state <= D_CHECK;
                D_CHECK: begin
                    if (walk) state <= dirty ? D_WREQ : D_NEXT;
                    else if (cbo) begin
                        case (cbo_func)
                            0: state <= matched ? D_DROP : FETCH;
                            1: state <= matched && dirty ? D_WREQ : FETCH;
                            2: state <= !matched ? FETCH : dirty ? D_WREQ : D_DROP;
                            4: state <= !matched && dirty ? D_WREQ : D_ZERO;
                            default: state <= FETCH;
                        endcase
                    end else if (matched && word_load) begin
                        // The selected word is already in a register.
                        wb_en <= 1;
                        state <= PICK;
                    end else if (matched) state <= D_ACCESS;
                    else state <= dirty ? D_WREQ : D_RREQ;
                end
                D_WREQ: if (dbus_wm_rdy) state <= D_WWAIT;
                D_WWAIT: if (dbus_wm_complete) begin
                    if (!dbus_wm_success) state <= D_WREQ;
                    else if (walk) state <= D_NEXT;
                    else if (!cbo) state <= D_RREQ;
                    else if (cbo_func == 4) state <= D_ZERO;
                    else state <= cbo_func == 1 ? D_CLEAN : D_DROP;
                end
                D_RREQ: if (dbus_rm_rdy) state <= D_RWAIT;
                D_RWAIT: if (dbus_rm_complete)
                    state <= dbus_rm_success ? D_FILL : D_RREQ;
                D_FILL: state <= D_READ;
                D_DROP, D_CLEAN, D_ZERO: state <= FETCH;
                D_NEXT: begin
                    scan <= scan + 1;
                    if (&scan) begin
                        walk <= 0;
                        state <= FETCH;
                    end else state <= D_READ;
                end
                D_ACCESS, IO_WAIT: if (state == D_ACCESS || io_done) begin
                    if (|mask[7:4]) state <= D_READ;
                    else state <= store ? PICK : D_ALIGN;
                end
                D_ALIGN: state <= D_EXT;
                D_EXT: begin
                    wb_en <= 1;
                    state <= PICK;
                end
                default: state <= INIT;
            endcase
        end
    end
endmodule
