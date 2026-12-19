`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2025/11/07 00:36:46
// Design Name: 
// Module Name: dcache_pro
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module dcache_pro(
    input clk,
    input rst_n,
    
	// cpu interface //
	input [31:0] cpu_daddr_i,
    input [31:0]cpu_data_i,
    input [8:0] ex_index_i,
    input [17:0] mem_tag_i,
    input [17:0] mmu_tag_i,
    input direct_i,
    output fast_hit_o,
    input [3:0]mask_i,
    input cpu_req_wr,
    input cpu_req_rd,
	output wire [31:0] cpu_data_o,
    output dcache_rdy_o,
	output reg dcache_data_vld_o,
	output reg [1:0]d_exception,
	output hit_o, // combinational hit/miss for this cycle's request -- for the future MEM stage's hit=no-stall/miss=stall logic
	
	// MMU interface
	input invalidate_i,
	input flush_i,
	input writeback_i,
	input clean_all_i,       // fence.i: write back every dirty line (level, held until clean_done_o)
	output clean_done_o,     // one-cycle pulse when the whole-cache writeback walk has finished
	
	// mem interface //
	output reg [31:0] mem_addr,
	// AR, R
    input rm_rdy,
	input [255:0]rm_data,
	input rm_success,
	input rm_complete,
	output reg rm_vld,
	
	// AW, W
	input wm_rdy,
    output reg [255:0]wm_data,
    output reg wm_vld,
    
    //B
    input wm_success,
    input wm_complete 
);  
    
    // cpu valid
	reg data_vld;
	
	// way parameter //
	wire [17:0] line_tag [0:1];
    reg [1:0]cpu_wr;
    reg [1:0]mem_wr;  
	reg [1:0]wr_vld;
	reg [1:0]wr_dty;
	reg vld_i;
	reg dty_i;
	wire dty_0,dty_1;
    reg [17:0]cache_tag_i;
    wire [8:0]cache_idx_i;
    reg [2:0]cache_ofs_i; 
	reg [3:0]cache_mask;
    reg [31:0]cache_cpu_data_i;
    reg [255:0]cache_mem_data_i;
    wire [17:0]tag_i;
    wire [8:0]idx_i;
    wire [2:0]word_ofs_i;
    reg exception_laf;
    reg exception_saf;
    
    
    wire [255:0]mem_data_o1,mem_data_o0;
	
	// hold signal //
	reg hold_cpu_wr;
    reg [17:0]hold_tag_i;
    reg [8:0]hold_idx_i;
    reg [2:0]hold_word_ofs;
    reg [31:0]hold_data_i;
    reg [3:0]hold_mask;
    reg hold_match0;
    reg hold_match1;
    reg hold_wb;
	reg hold_flush;
	
	// decode address
	assign {tag_i, idx_i, word_ofs_i} = cpu_daddr_i[31:2];
	
    // replacement related parameter  //
    wire lru;
	reg do_lru;
    wire is_dty = lru ? dty_1 : dty_0;

    // hit_miss & replacement policy //
    wire [1:0] lookup_match;
    wire match1 = lookup_match[1];
    wire match0 = lookup_match[0];
	wire match = match0 | match1;
	wire comp_mode = cpu_req_rd | cpu_req_wr;
    wire hit =  comp_mode & match;
    assign hit_o = hit;

    // The EX or LSU set index arrives one cycle before every cache
    // request. Port A of each tag RAM reads that set, so a store can
    // compare the tag without a combinational RAM read on its write enables.
    // Port B serves refills, evictions and fence.i. Its registered tag
    // arrives alongside the indexed data in WM and CL_WM.
    // MEM selects the EX/MEM address for direct accesses and the MMU
    // address otherwise. Compare both tags in parallel, then select
    // the match bit so the path from direct_i skips the comparator.
    wire [1:0] fast_match;
    (* keep = "true" *) wire [1:0] mmu_match;
    assign lookup_match = direct_i ? fast_match : mmu_match;
    assign fast_hit_o = |fast_match;
    // Commit the valid bit one cycle after the tag, so a comparison
    // never drives a distributed-RAM write enable in the same cycle.
    // The arrays survive reset, so a queued update must commit too.
    reg [8:0] valid_index_q;
    reg [1:0] valid_we_q = 2'b00;
    always @(posedge clk) begin
        valid_index_q <= cache_idx_i;
        valid_we_q <= wr_vld;
    end
    genvar way;
    generate for (way = 0; way < 2; way = way + 1) begin : admission
        (* ram_style = "distributed" *) reg [17:0] tags [0:511];
        (* ram_style = "distributed" *) reg valid [0:511];
        reg [17:0] tag_q, line_tag_q, write_tag_q;
        reg valid_q, write_valid_q, bypass_q;
        reg committing_q, commit_value_q;
        wire lookup_valid = committing_q ? commit_value_q : valid_q;
        integer i;
        initial begin
            for (i = 0; i < 512; i = i + 1)
                valid[i] = 1'b0;
        end
        always @(posedge clk) begin
            if (mem_wr[way])
                tags[cache_idx_i] <= cache_tag_i;
            line_tag_q <= tags[cache_idx_i];
            tag_q <= tags[ex_index_i];
            if (valid_we_q[way])
                valid[valid_index_q] <= write_valid_q;
            valid_q <= valid[ex_index_i];
            // The committing write needs only valid-bit forwarding.
            // A newer update to the same set forwards both fields.
            committing_q <= valid_we_q[way] && valid_index_q == ex_index_i;
            commit_value_q <= write_valid_q;
            bypass_q <= wr_vld[way] && cache_idx_i == ex_index_i;
            write_tag_q <= cache_tag_i;
            write_valid_q <= vld_i;
        end
        assign line_tag[way] = line_tag_q;
        assign fast_match[way] = bypass_q ?
            (write_valid_q && write_tag_q == mem_tag_i) :
            (lookup_valid && tag_q == mem_tag_i);
        assign mmu_match[way] = bypass_q ?
            (write_valid_q && write_tag_q == mmu_tag_i) :
            (lookup_valid && tag_q == mmu_tag_i);
    end endgenerate

    // FSM parameter //
    parameter IDLE = 0;//000   
	parameter WM = 1;  //001    // 
	parameter WMEND = 2;//010
	parameter RM = 3;   //011
	parameter RMEND = 4;//100
	parameter EXC = 5;  //101
	parameter RECOMP = 6;//110  // Recompare when miss
	parameter CL_SCAN = 7;      // fence.i walk: look for a dirty way at walk_idx
	parameter CL_WM = 8;        // fence.i walk: write that line to memory
	parameter CL_WMEND = 9;     // fence.i walk: wait for the write response, then clear dirty
	parameter CL_DONE = 10;     // fence.i walk: all 512 sets clean

    reg [3:0]cs, ns;

    // Replacement state cannot change between a miss and its replay.
    // Carry the choice with the request to keep asynchronous LRU lookup
    // off the refill, writeback and returning word control paths.
    reg victim;
    always @(posedge clk)
        if (cs == IDLE)
            victim <= lru;

	// fence.i whole-cache writeback walk state
	wire [8:0] walk_idx = hold_idx_i;
	reg walk_way;
    wire [17:0] walk_tag = walk_way ? line_tag[1] : line_tag[0];
    wire walk_dty0, walk_dty1;
	assign clean_done_o = (cs == CL_DONE);

    // Miss handling and the flush walk are mutually exclusive. Sharing
    // their index leaves a two-input mux on the tag and data addresses.
    assign cache_idx_i = (cs == IDLE) ? idx_i : hold_idx_i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            hold_idx_i <= 9'd0;
        else if (cs == IDLE)
            hold_idx_i <= clean_all_i ? 9'd0 : idx_i;
        else if (cs == CL_SCAN && !(walk_dty0 || walk_dty1))
            hold_idx_i <= hold_idx_i + 9'd1;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            walk_way <= 0;
        end else if (cs == CL_SCAN && (walk_dty0 || walk_dty1)) begin
            walk_way <= ~walk_dty0;
        end
    end

	// signal hold //
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			hold_cpu_wr      <= 0;
			hold_tag_i       <= 0;
			hold_word_ofs	 <= 0;
			hold_data_i      <= 0;
			hold_flush       <= 0;
			hold_wb          <= 0;
			hold_mask        <= 0;
			hold_match0      <= 0;
            hold_match1      <= 0;end
		else if(cs == IDLE)begin 
			hold_cpu_wr      <=  cpu_req_wr;
            hold_tag_i       <=  tag_i;
            hold_word_ofs    <=  word_ofs_i;
            hold_data_i      <=  cpu_data_i;
			hold_flush       <=  flush_i;
            hold_wb          <=  writeback_i;
            hold_mask        <=  mask_i; 
            hold_match0      <= match0;
            hold_match1      <= match1;end
    end
    
    // state control //
    always@(posedge clk or negedge rst_n)begin //state update
        if(!rst_n)
            cs <= IDLE;
        else
            cs <= ns;
    end
    
	// state transfer //
    always@(*)begin
        ns = IDLE;
		case(cs)
			IDLE :  if(clean_all_i)
						ns = CL_SCAN;
					else if(flush_i | writeback_i)begin
						ns = (match1 & dty_1 | match0 & dty_0) ? WM : IDLE;
					end
					else if(invalidate_i | hit | !comp_mode ) begin
						ns = IDLE;
					end
					else if(is_dty)
						ns = WM;
					else
						ns = RM;
			WM : 	if(wm_rdy)
						ns = WMEND;
					else
						ns = WM;
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						ns = (hold_wb | hold_flush) ? IDLE : RM;
					end
				    else if(wm_complete & ~wm_success)
				        ns = IDLE;
					else
						ns = WMEND;
			RM : 	if(rm_rdy)
						ns = RMEND;
					else
						ns = RM;
			RMEND : if(rm_complete)begin
						ns = rm_success ? RECOMP : IDLE;
					end
					else 
						ns = RMEND;
			RECOMP: begin
			            ns = IDLE;
			        end               
			CL_SCAN:if(walk_dty0 | walk_dty1)
						ns = CL_WM;
					else if(walk_idx == 9'd511)
						ns = CL_DONE;
					else
						ns = CL_SCAN;
			CL_WM : if(wm_rdy)
						ns = CL_WMEND;
					else
						ns = CL_WM;
			CL_WMEND: if(wm_complete)   // rescan the same set: the other way may be dirty too
						ns = CL_SCAN;
					else
						ns = CL_WMEND;
			CL_DONE: ns = IDLE;
			default:ns = IDLE;
		endcase
	end

    always@(*)begin
		data_vld = 0;
        do_lru = 0;
        vld_i = 0;
        wr_vld = 2'b00;
        cpu_wr = 2'b00;
        dty_i = 0;
        wr_dty = 2'b00;
        mem_wr = 2'b00;
        {exception_saf,exception_laf} = 0;
		case(cs)
			IDLE :  if(flush_i | writeback_i)begin
						wr_vld = flush_i ? {match1& ~dty_1,match0& ~dty_0} : 2'b00;
						data_vld = ns == IDLE;
					end
					else if(invalidate_i) begin
                        wr_vld = {match1,match0};
						wr_dty = {match1,match0};
						data_vld = 1;
					end
                    else begin
                        // A store hitting either way needs only its own
                        // tag comparison to set the BRAM byte enables.
                        cpu_wr = {match1,match0} & {2{cpu_req_wr}};
                        wr_dty = cpu_wr;
                        dty_i = cpu_req_wr & hit;
                        do_lru = hit;
                        data_vld = hit;
                    end
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						wr_dty = (hold_wb | hold_flush) ? {hold_match1, hold_match0} : {victim, ~victim};
						wr_vld = {hold_match1 & hold_flush, hold_match0 & hold_flush};
						//dty_i = 0;
						data_vld = ns == IDLE;
					end
				    else if(wm_complete & ~wm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			RMEND : if(rm_complete & rm_success)begin
					    mem_wr = {victim, ~victim};
						wr_dty = mem_wr;
						wr_vld = mem_wr;
						vld_i = 1;
					end
				    else if(rm_complete & ~rm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			// DMA handoff via fence.i. A set is invalidated only once both
            // ways are clean, including lines shared with adjacent tensors.
            CL_SCAN: if (!(walk_dty0 | walk_dty1))
                        wr_vld = 2'b11;
            CL_WMEND: if(wm_complete)   // clear dirty even on a failed write, so the walk always terminates
						wr_dty = {walk_way, ~walk_way};
			RECOMP: begin
                        //cpu_wr = {(hold_tag_i == tag_1) & hold_cpu_wr, (hold_tag_i == tag_0) & hold_cpu_wr};
                        cpu_wr = {victim & hold_cpu_wr, ~victim & hold_cpu_wr};
                        do_lru = 1;
                        dty_i  = hold_cpu_wr;
                        wr_dty = cpu_wr;
						data_vld = 1;
			        end            
		endcase
	end
	
	always@(posedge clk or negedge rst_n)begin
	   if(!rst_n)begin
            d_exception <= 0;
	   end
	   else begin
	       d_exception <= {exception_saf,exception_laf};
	   end
	end

    
	// Define cache input
	always@(*)begin
		if(cs == IDLE)begin
			cache_tag_i = tag_i;
			cache_ofs_i = word_ofs_i;
			cache_mask = mask_i;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = cpu_data_i;end
		else if(cs == WM)begin //RO cache, tag & data
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs == WMEND)begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs == RM)begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs == RMEND)begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
		else if(cs == CL_SCAN || cs == CL_WM || cs == CL_WMEND)begin
			cache_tag_i = walk_tag;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs == RECOMP)begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = hold_word_ofs;
			cache_mask = hold_mask;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = hold_data_i;end
		else begin
			cache_tag_i = 0;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
	end
	
	
    // A store updates metadata immediately. Commit its bytes one edge
    // later, leaving only registered store controls on the BRAM enables.
    // A refill cannot compete: RMEND is entered only from RM or RMEND,
    // neither of which issues stores. As with the tag and dirty arrays,
    // the pending write survives a reset and commits on the next edge.
    reg [1:0] post_way = 2'b00;
    reg [8:0] post_index;
    reg [2:0] post_word;
    reg [3:0] post_mask;
    reg [31:0] post_data;
    wire [8:0] write_index = (cs == RMEND) ? hold_idx_i : post_index;
    always @(posedge clk) begin
        post_way <= cpu_wr;
        post_index <= cache_idx_i;
        post_word <= cache_ofs_i;
        post_mask <= cache_mask;
        post_data <= cache_cpu_data_i;
    end

    // READ_FIRST returns the old bytes on a simultaneous read and write.
    // Capture the correction with the RAM output, including on the cycle
    // that starts an eviction, a flush or a fence.i writeback.
    wire [1:0] collision = post_way & {2{post_index == cache_idx_i}};
    reg [1:0] collision_q;
    reg [31:0] line_mask_q, forward_data_q;
    always @(posedge clk) begin
        collision_q <= collision;
        line_mask_q <= {28'd0,post_mask} << {post_word,2'b00};
        forward_data_q <= post_data;
    end

    wire writeback_way = (cs == CL_WM) ? walk_way :
                         (hold_flush || hold_wb) ? hold_match1 : victim;
    wire [255:0] raw_line = writeback_way ? mem_data_o1 : mem_data_o0;
    integer offset;
    always @(*) begin
        rm_vld = (cs == RM);
        wm_vld = (cs == WM) || (cs == CL_WM);
        mem_addr = 0;
        wm_data = 0;
        if (wm_vld) begin
            mem_addr = {line_tag[writeback_way], hold_idx_i, 5'd0};
            wm_data = raw_line;
            for (offset = 0; offset < 32; offset = offset + 1)
                if (collision_q[writeback_way] && line_mask_q[offset])
                    wm_data[offset*8 +: 8] = forward_data_q[(offset%4)*8 +: 8];
        end else if (rm_vld) begin
            mem_addr = {hold_tag_i, hold_idx_i, 5'd0};
        end
    end

	// output logic
    assign dcache_rdy_o = (cs == IDLE);
    
    // Select the newest byte at the RAM edge. The current store takes
    // precedence over one committing to the same word. Unchanged lanes
    // still come straight from the selected BRAM. A fill is replayed in
    // RECOMP after the new line has landed.
    // A flush that completes immediately never returns a valid way.
    // A dirty flush waits for WMEND, as does a dirty writeback.
    wire selected_way = (cs == RECOMP) ? victim :
                        (cs == WMEND) ? (hold_match1 && !hold_flush) :
                        (match1 && !flush_i && (writeback_i || !invalidate_i));
    wire [2:0] selected_word = (cs == IDLE) ? word_ofs_i : hold_word_ofs;
    wire [15:0] selected_bank = 16'h1 << {selected_way,selected_word};
    wire [3:0] store_lanes = {4{|cpu_wr}} & cache_mask;
    wire [511:0] bank_data = {mem_data_o1,mem_data_o0};
    wire [7:0] committing_word = 8'h1 << post_word;
    wire [15:0] committing_bank = {committing_word & {8{collision[1]}},
                                  committing_word & {8{collision[0]}}};
    wire forward_word = collision[selected_way] && post_word == selected_word;
    reg [3:0] store_q, forward_q;
    reg [15:0] read_q [0:3];
    integer lane;
    always @(posedge clk) begin
        store_q <= store_lanes;
        forward_q <= {4{forward_word}} & post_mask & ~store_lanes;
        for (lane = 0; lane < 4; lane = lane + 1)
            read_q[lane] <= store_lanes[lane] ? 16'd0 :
                selected_bank & ~(committing_bank & {16{post_mask[lane]}});
    end
    // Six LUTs can each mask and combine three of the 18 sources.
    // One final OR leaves two LUT levels from BRAM to the load unit.
    wire [575:0] sources = {hold_data_i, forward_data_q, bank_data};
    genvar bit_idx, group;
    generate
        for (bit_idx = 0; bit_idx < 32; bit_idx = bit_idx + 1) begin : load_bit
            localparam BYTE_IDX = bit_idx / 8;
            wire [17:0] select = {store_q[BYTE_IDX], forward_q[BYTE_IDX], read_q[BYTE_IDX]};
            (* keep = "true" *) wire [5:0] partial;
            for (group = 0; group < 6; group = group + 1) begin : combine
                localparam FIRST = 3 * group;
                assign partial[group] =
                    (select[FIRST]     & sources[32*FIRST + bit_idx]) |
                    (select[FIRST + 1] & sources[32*(FIRST + 1) + bit_idx]) |
                    (select[FIRST + 2] & sources[32*(FIRST + 2) + bit_idx]);
            end
            assign cpu_data_o[bit_idx] = |partial;
        end
    endgenerate

    always@(posedge clk or negedge rst_n)begin
		if(!rst_n)
			dcache_data_vld_o <= 0;
		else
			dcache_data_vld_o <= data_vld; 
	end
    

    
    // instance construction //
    lru_1b lru_arr(clk, do_lru, cache_idx_i, lru);
	
    way_32Bx512 way0(
        .clk(clk),
        .cpu_wr(post_way[0]),
        .mem_wr(mem_wr[0]),
		.wr_dty(wr_dty[0]),
		.dty_i(dty_i),
        .mask(post_mask),
        .index(cache_idx_i), .write_index(write_index),
        .word_offset(post_word),
        .cpu_data_i(post_data),
        .mem_data_i(cache_mem_data_i),
        .mem_data_o(mem_data_o0),
        .lookup_index(idx_i), .scan_index(walk_idx),
        .scan_dirty(walk_dty0),
        .dty_o(dty_0)
    );
    
    way_32Bx512 way1(
        .clk(clk),
        .cpu_wr(post_way[1]),
        .mem_wr(mem_wr[1]),
		.wr_dty(wr_dty[1]),
		.dty_i(dty_i),
        .mask(post_mask),
        .index(cache_idx_i), .write_index(write_index),
        .word_offset(post_word),
        .cpu_data_i(post_data),
        .mem_data_i(cache_mem_data_i),
        .mem_data_o(mem_data_o1),
        .lookup_index(idx_i), .scan_index(walk_idx),
        .scan_dirty(walk_dty1),
        .dty_o(dty_1)
    );
endmodule
