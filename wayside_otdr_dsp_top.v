// ========================================================================================
// MODULE 1: wayside_otdr_dsp_top.v | IEEE 1364-2005 (Verilog-2005) Wayside DSP Pipeline
// Target:   Artix-7 class architectural bound (xc7a35ticsg324-1L) | f_clk = 100.0 MHz
// Latency:  30 Clock Cycles (300.0 ns): CORDIC(16) + Sub/Mask(4) + Biquad(6)
//           + Single-BRAM Energy Window(3) + 4-State Occupancy FSM(1)
// Note:     Requires 3 flush cycles (flush_en=1, fifo_rd_valid=0) at end of each
//           5,000-bin pulse burst to drain bins 4997..4999 through the 5-bin window.
//           All neighbor energies (k-2..k+2) originate from the same laser pulse n.
// ========================================================================================
`timescale 1ns / 1ps

module wayside_otdr_dsp_top #(
    parameter [27:0] P_MIN_THRESH = 28'd16384,   // -14.0 dB Rayleigh fading threshold
    parameter [31:0] E_TH_HIGH    = 32'd4500000, // +12.0 dB Schmitt upper energy threshold
    parameter [31:0] E_TH_LOW     = 32'd1125000  //  +6.0 dB Schmitt lower energy threshold
)(
    input  wire               clk_100m,          // 100.0 MHz synchronous master clock
    input  wire               rst_n,             // Active-low synchronous hardware reset
    input  wire               fifo_rd_valid,     // CDC FIFO valid strobe (5,000 bins/pulse)
    input  wire               flush_en,          // 3-cycle end-of-pulse window flush strobe
    input  wire        [12:0] bin_idx_in,        // Spatial gauge bin index k in [0, 4999]
    input  wire signed [13:0] i_in,              // 14-bit DDC baseband In-Phase I_k[n]
    input  wire signed [13:0] q_in,              // 14-bit DDC baseband Quadrature Q_k[n]
    output reg                wayside_out_valid, // Asserted after 30-cycle pipeline latency
    output reg         [12:0] bin_idx_out,       // Aligned spatial gauge bin index k
    output reg                s1_primary_occ,    // S1: instantaneous primary energy flag
    output reg                s2_adj_occ,        // S2: neighbor energy/latch continuity
    output reg          [1:0] halt_fsm_state     // FSM (00:Vac, 01:Mov, 10:Halt, 11:Exit)
);

    // --- STAGE 1: 16-Stage Unrolled Q1.15 BAM Vectoring CORDIC & Power (Cycles 1..16) ---
    wire signed [15:0] atan_lut [0:14];
    assign atan_lut[0]  = 16'sd8192;  assign atan_lut[1]  = 16'sd4836;
    assign atan_lut[2]  = 16'sd2555;  assign atan_lut[3]  = 16'sd1297;
    assign atan_lut[4]  = 16'sd651;   assign atan_lut[5]  = 16'sd326;
    assign atan_lut[6]  = 16'sd163;   assign atan_lut[7]  = 16'sd81;
    assign atan_lut[8]  = 16'sd41;    assign atan_lut[9]  = 16'sd20;
    assign atan_lut[10] = 16'sd10;    assign atan_lut[11] = 16'sd5;
    assign atan_lut[12] = 16'sd3;     assign atan_lut[13] = 16'sd1;
    assign atan_lut[14] = 16'sd1;

    wire signed [27:0] i_sq  = i_in * i_in;      // Exact 28-bit signed squaring
    wire signed [27:0] q_sq  = q_in * q_in;
    wire signed [21:0] i_ext = $signed({{2{i_in[13]}}, i_in, 6'b000000}); // 6 guard bits
    wire signed [21:0] q_ext = $signed({{2{q_in[13]}}, q_in, 6'b000000});

    reg signed [21:0] cx [0:15], cy [0:15];
    reg signed [15:0] cz [0:15];
    reg        [27:0] pwr_pipe [0:15];
    reg        [12:0] bin_pipe [0:15];
    reg        [15:0] val_pipe;
    reg        [15:0] fl_pipe;
    integer stg;

    always @(posedge clk_100m) begin
        if (!rst_n) begin
            val_pipe <= 16'd0;
            fl_pipe  <= 16'd0;
            for (stg = 0; stg < 16; stg = stg + 1) begin
                cx[stg]       <= 22'sd0; cy[stg] <= 22'sd0; cz[stg] <= 16'sd0;
                pwr_pipe[stg] <= 28'd0;  bin_pipe[stg] <= 13'd0;
            end
        end else begin
            val_pipe[0] <= fifo_rd_valid;
            fl_pipe[0]  <= flush_en;
            bin_pipe[0] <= bin_idx_in;
            pwr_pipe[0] <= $unsigned(i_sq) + $unsigned(q_sq);
            // Cycle 1: Coarse quadrant folding into right half-plane (X0 >= 0)
            if (i_in < 0 && q_in >= 0) begin
                cx[0] <= q_ext;  cy[0] <= -i_ext; cz[0] <= 16'sd16384;
            end else if (i_in < 0 && q_in < 0) begin
                cx[0] <= -q_ext; cy[0] <= i_ext;  cz[0] <= -16'sd16384;
            end else begin
                cx[0] <= i_ext;  cy[0] <= q_ext;  cz[0] <= 16'sd0;
            end
            // Cycles 2..16: 15 unrolled shift-and-add vectoring micro-rotations
            for (stg = 0; stg < 15; stg = stg + 1) begin
                val_pipe[stg+1] <= val_pipe[stg];
                fl_pipe[stg+1]  <= fl_pipe[stg];
                bin_pipe[stg+1] <= bin_pipe[stg];
                pwr_pipe[stg+1] <= pwr_pipe[stg];
                if (cy[stg] >= 0) begin
                    cx[stg+1] <= cx[stg] + (cy[stg] >>> stg);
                    cy[stg+1] <= cy[stg] - (cx[stg] >>> stg);
                    cz[stg+1] <= cz[stg] + atan_lut[stg];
                end else begin
                    cx[stg+1] <= cx[stg] - (cy[stg] >>> stg);
                    cy[stg+1] <= cy[stg] + (cx[stg] >>> stg);
                    cz[stg+1] <= cz[stg] - atan_lut[stg];
                end
            end
        end
    end

    // --- STAGE 2: Double-Diff Subtractor & Rayleigh Fading-Mask Gate (Cycles 17..20) ---
    reg signed [15:0] phi_prev_bin, dphi_sp_r1, dphi_sp_r2, bram_sp_prev_r2, dphi_db_r3;
    reg signed [15:0] bram_mk_prev_r3, dphi_masked_r4;
    reg        [27:0] pwr_prev_bin;
    reg               fade_val_r1, fade_val_r2, fade_val_r3;
    reg        [12:0] b_r1, b_r2, b_r3, b_r4;
    reg         [3:0] sub_val, sub_fl;
    reg signed [15:0] bram_spatial_prev [0:4999];
    reg signed [15:0] bram_masked_prev  [0:4999];

    wire signed [15:0] dphi_adj_w = (b_r3 == 13'd0) ? bram_mk_prev_r3 : dphi_masked_r4;
    wire signed [16:0] dphi_sum_w = $signed({bram_mk_prev_r3[15], bram_mk_prev_r3}) +
                                    $signed({dphi_adj_w[15], dphi_adj_w});
    wire signed [16:0] dphi_avg_ext = dphi_sum_w >>> 1;
    wire signed [15:0] dphi_avg_w   = $signed(dphi_avg_ext[15:0]);
    wire signed [15:0] dphi_mux_w   = fade_val_r3 ? dphi_db_r3 : dphi_avg_w;

    always @(posedge clk_100m) begin
        if (!rst_n) begin
            sub_val <= 4'd0; sub_fl <= 4'd0;
            phi_prev_bin <= 16'sd0; pwr_prev_bin <= 28'd0;
            dphi_sp_r1 <= 16'sd0; dphi_sp_r2 <= 16'sd0; dphi_db_r3 <= 16'sd0;
            dphi_masked_r4 <= 16'sd0;
            fade_val_r1 <= 1'b0; fade_val_r2 <= 1'b0; fade_val_r3 <= 1'b0;
            b_r1 <= 13'd0; b_r2 <= 13'd0; b_r3 <= 13'd0; b_r4 <= 13'd0;
        end else begin
            sub_val <= {sub_val[2:0], val_pipe[15]};
            sub_fl  <= {sub_fl[2:0],  fl_pipe[15]};
            // Cycle 17: Spatial difference (M=1) & dual-bin envelope power check
            if (val_pipe[15]) begin
                phi_prev_bin <= cz[15];
                pwr_prev_bin <= pwr_pipe[15];
                b_r1         <= bin_pipe[15];
                dphi_sp_r1   <= (bin_pipe[15] == 13'd0) ? 16'sd0 : (cz[15] - phi_prev_bin);
                fade_val_r1  <= (bin_pipe[15] == 13'd0) ? (pwr_pipe[15] >= P_MIN_THRESH) :
                                ((pwr_pipe[15] >= P_MIN_THRESH) &&
                                 (pwr_prev_bin >= P_MIN_THRESH));
            end
            // Cycle 18: READ_FIRST spatial BRAM fetch & fade-gated update
            if (sub_val[0]) begin
                b_r2 <= b_r1; dphi_sp_r2 <= dphi_sp_r1; fade_val_r2 <= fade_val_r1;
                bram_sp_prev_r2 <= bram_spatial_prev[b_r1];
                if (fade_val_r1) bram_spatial_prev[b_r1] <= dphi_sp_r1;
            end
            // Cycle 19: Temporal double-difference & prior masked phase fetch
            if (sub_val[1]) begin
                b_r3 <= b_r2; fade_val_r3 <= fade_val_r2;
                dphi_db_r3      <= dphi_sp_r2 - bram_sp_prev_r2;
                bram_mk_prev_r3 <= bram_masked_prev[b_r2];
            end
            // Cycle 20: Combinational 2:1 fading-mask gate output commit
            if (sub_val[2]) begin
                b_r4 <= b_r3;
                dphi_masked_r4         <= dphi_mux_w;
                bram_masked_prev[b_r3] <= dphi_mux_w;
            end
        end
    end

    // --- STAGE 3: Transposed DF-II Q16.16 Biquad IIR & 5000x128b BRAM (Cycles 21..26) ---
    localparam signed [63:0] B0_Q16 =  64'sd6091;
    localparam signed [63:0] B2_Q16 = -64'sd6091;
    localparam signed [63:0] A1_Q16 = -64'sd118185;
    localparam signed [63:0] A2_Q16 =  64'sd53355;

    reg [127:0] bram_iir_ctx [0:4999]; // {w1_s1, w2_s1, w1_s2, w2_s2}
    reg  [31:0] bram_energy  [0:4999]; // Single 1R1W energy table (160 kb)
    reg   [1:0] bram_fsm_st  [0:4999]; // Per-bin 2-bit FSM state (10 kb)
    reg [127:0] ctx_rd_r1;

    // Power-on zero initialization (matches FPGA BRAM bitstream INIT=0 for simulation)
    integer init_k;
    initial begin
        for (init_k = 0; init_k < 5000; init_k = init_k + 1) begin
            bram_spatial_prev[init_k] = 16'sd0;
            bram_masked_prev[init_k]  = 16'sd0;
            bram_iir_ctx[init_k]      = 128'd0;
            bram_energy[init_k]       = 32'd0;
            bram_fsm_st[init_k]       = 2'b00;
        end
    end

    reg   [5:0] iir_val, iir_fl;
    reg  [12:0] ib [0:5];
    reg signed [15:0] x_r1;
    reg signed [31:0] x_s1_r2, x_s1_r3;
    reg signed [31:0] w1_s1_r2, w2_s1_r2, w1_s2_r2, w2_s2_r2;
    reg signed [31:0] w2_s1_r3, w1_s2_r3, w2_s2_r3, w1_s2_r4, w2_s2_r4;
    reg signed [31:0] y_s1_r3, y_s1_r4, y_s1_r5, w1_s1_n, w2_s1_n;
    reg signed [31:0] w1_s1_r5, w2_s1_r5, w2_s2_r5, y_s2_r5, y_s2_r6;
    reg        [31:0] e_cur_r6;
    reg         [1:0] st_cur_r6;

    // Explicit $signed() casts guarantee arithmetic right-shift in IEEE 1364-2005
    wire signed [63:0] w1_s1_ext = $signed({{32{w1_s1_r2[31]}}, w1_s1_r2}) <<< 16;
    wire signed [63:0] w2_s1_ext = $signed({{32{w2_s1_r3[31]}}, w2_s1_r3}) <<< 16;
    wire signed [63:0] w1_s2_ext = $signed({{32{w1_s2_r4[31]}}, w1_s2_r4}) <<< 16;
    wire signed [63:0] w2_s2_ext = $signed({{32{w2_s2_r5[31]}}, w2_s2_r5}) <<< 16;

    wire signed [15:0] y_int_w  = $signed(y_s2_r6[31:16]);
    wire signed [31:0] y_sq_s   = y_int_w * y_int_w;
    wire        [31:0] y_sq_w   = y_sq_s[31:0];
    wire        [32:0] e_sum_w  = {1'b0, e_cur_r6 - (e_cur_r6 >> 4)} + {1'b0, y_sq_w};
    wire        [31:0] e_next_w = e_sum_w[32] ? 32'hFFFF_FFFF : e_sum_w[31:0];

    // 64-bit Q16.16 MAC products sliced explicitly to 32-bit signed Q16.16
    wire signed [63:0] y1_mac_w   = (B0_Q16 * x_s1_r2 + w1_s1_ext) >>> 16;
    wire signed [63:0] w1s1_mac_w = (w2_s1_ext - A1_Q16 * y_s1_r3) >>> 16;
    wire signed [63:0] w2s1_mac_w = (B2_Q16 * x_s1_r3 - A2_Q16 * y_s1_r3) >>> 16;
    wire signed [63:0] y2_mac_w   = (B0_Q16 * y_s1_r4 + w1_s2_ext) >>> 16;
    wire signed [63:0] w1s2_mac_w = (w2_s2_ext - A1_Q16 * y_s2_r5) >>> 16;
    wire signed [63:0] w2s2_mac_w = (B2_Q16 * y_s1_r5 - A2_Q16 * y_s2_r5) >>> 16;

    always @(posedge clk_100m) begin
        if (!rst_n) begin
            iir_val <= 6'd0; iir_fl <= 6'd0;
            e_cur_r6 <= 32'd0; st_cur_r6 <= 2'b00;
        end else begin
            iir_val <= {iir_val[4:0], sub_val[3]};
            iir_fl  <= {iir_fl[4:0],  sub_fl[3]};
            // Cycle 21: Context BRAM synchronous read
            ib[0] <= b_r4; x_r1 <= dphi_masked_r4; ctx_rd_r1 <= bram_iir_ctx[b_r4];
            // Cycle 22: State unpack & Q16.16 alignment
            ib[1] <= ib[0]; x_s1_r2 <= $signed({x_r1, 16'd0});
            {w1_s1_r2, w2_s1_r2, w1_s2_r2, w2_s2_r2} <= ctx_rd_r1;
            // Cycle 23: Biquad Stage 1 output MAC
            ib[2] <= ib[1]; x_s1_r3 <= x_s1_r2;
            w2_s1_r3 <= w2_s1_r2; w1_s2_r3 <= w1_s2_r2; w2_s2_r3 <= w2_s2_r2;
            y_s1_r3  <= $signed(y1_mac_w[31:0]);
            // Cycle 24: Biquad Stage 1 state update
            ib[3] <= ib[2]; y_s1_r4 <= y_s1_r3;
            w1_s2_r4 <= w1_s2_r3; w2_s2_r4 <= w2_s2_r3;
            w1_s1_n  <= $signed(w1s1_mac_w[31:0]);
            w2_s1_n  <= $signed(w2s1_mac_w[31:0]);
            // Cycle 25: Biquad Stage 2 output MAC
            ib[4] <= ib[3]; y_s1_r5 <= y_s1_r4;
            w1_s1_r5 <= w1_s1_n; w2_s1_r5 <= w2_s1_n; w2_s2_r5 <= w2_s2_r4;
            y_s2_r5  <= $signed(y2_mac_w[31:0]);
            // Cycle 26: Biquad Stage 2 state commit + energy & FSM state fetch
            ib[5] <= ib[4]; y_s2_r6 <= y_s2_r5;
            if (iir_val[4]) begin
                bram_iir_ctx[ib[4]] <= {
                    w1_s1_r5, w2_s1_r5, w1s2_mac_w[31:0], w2s2_mac_w[31:0]
                };
            end
            e_cur_r6  <= bram_energy[ib[4]];
            st_cur_r6 <= bram_fsm_st[ib[4]];
        end
    end

    // --- STAGE 4: Pulse-Synchronous 5-Bin Energy Window & FSM (Cycles 27..30) ---
    reg [31:0] e_w  [0:4]; // e_w[0]=k+2, [1]=k+1, [2]=k, [3]=k-1, [4]=k-2 (all pulse n)
    reg  [1:0] st_w [0:3]; // st_w[1]=k+1, [2]=k, [3]=k-1
    reg [12:0] bw   [0:2];
    reg  [2:0] win_val;
    integer wi;

    wire [12:0] b_eval = bw[2];
    wire [31:0] e_kp2 = (b_eval <= 13'd4997) ? e_w[0] : 32'd0;
    wire [31:0] e_kp1 = (b_eval <= 13'd4998) ? e_w[1] : 32'd0;
    wire [31:0] e_k   = e_w[2];
    wire [31:0] e_km1 = (b_eval >= 13'd1)    ? e_w[3] : 32'd0;
    wire [31:0] e_km2 = (b_eval >= 13'd2)    ? e_w[4] : 32'd0;
    wire  [1:0] st_kp1 = (b_eval <= 13'd4998) ? st_w[1] : 2'b00;
    wire  [1:0] st_k   = st_w[2];
    wire  [1:0] st_km1 = (b_eval >= 13'd1)    ? st_w[3] : 2'b00;

    wire adj_hi_w = (e_kp1 >= E_TH_HIGH) || (e_km1 >= E_TH_HIGH);
    wire far_hi_w = (e_kp2 >= E_TH_HIGH) || (e_km2 >= E_TH_HIGH);
    wire adj_occ_w = (e_kp1 >= E_TH_LOW) || (e_km1 >= E_TH_LOW) ||
                     (st_kp1 != 2'b00)   || (st_km1 != 2'b00);

    always @(posedge clk_100m) begin
        if (!rst_n) begin
            win_val <= 3'd0;
            wayside_out_valid <= 1'b0; bin_idx_out <= 13'd0;
            s1_primary_occ <= 1'b0; s2_adj_occ <= 1'b0; halt_fsm_state <= 2'b00;
            for (wi = 0; wi < 5; wi = wi + 1) e_w[wi] <= 32'd0;
            for (wi = 0; wi < 4; wi = wi + 1) st_w[wi] <= 2'b00;
            for (wi = 0; wi < 3; wi = wi + 1) bw[wi] <= 13'd0;
        end else begin
            // Cycles 27..29: Update single BRAM and shift pulse-synchronous 5-bin window
            if (iir_val[5] || iir_fl[5]) begin
                win_val <= {win_val[1:0], iir_val[5]};
                if (iir_val[5]) bram_energy[ib[5]] <= e_next_w;
                e_w[0]  <= iir_val[5] ? e_next_w : 32'd0;
                e_w[1]  <= e_w[0]; e_w[2] <= e_w[1]; e_w[3] <= e_w[2]; e_w[4] <= e_w[3];
                st_w[0] <= iir_val[5] ? st_cur_r6 : 2'b00;
                st_w[1] <= st_w[0]; st_w[2] <= st_w[1]; st_w[3] <= st_w[2];
                bw[0]   <= ib[5]; bw[1] <= bw[0]; bw[2] <= bw[1];
            end
            // Cycle 30: 4-state Stateful Spatial Block-Occupancy FSM evaluation
            wayside_out_valid <= win_val[2] && (iir_val[5] || iir_fl[5]);
            if (win_val[2] && (iir_val[5] || iir_fl[5])) begin
                bin_idx_out    <= b_eval;
                s1_primary_occ <= (e_k >= E_TH_HIGH); // Distinct instantaneous energy flag
                s2_adj_occ     <= adj_occ_w;          // Distinct neighbor continuity flag
                case (st_k)
                    2'b00: begin // VACANT
                        if (e_k >= E_TH_HIGH) begin
                            bram_fsm_st[b_eval] <= 2'b01; halt_fsm_state <= 2'b01;
                        end else begin
                            bram_fsm_st[b_eval] <= 2'b00; halt_fsm_state <= 2'b00;
                        end
                    end
                    2'b01: begin // MOVING_OCC
                        if (e_k < E_TH_LOW) begin
                            bram_fsm_st[b_eval] <= adj_hi_w ? 2'b11 : 2'b10;
                            halt_fsm_state      <= adj_hi_w ? 2'b11 : 2'b10;
                        end else begin
                            halt_fsm_state <= 2'b01;
                        end
                    end
                    2'b10: begin // HALTED_LATCH (indefinite stationary retention)
                        if (e_k >= E_TH_HIGH) begin
                            bram_fsm_st[b_eval] <= 2'b01; halt_fsm_state <= 2'b01;
                        end else if (adj_hi_w) begin
                            bram_fsm_st[b_eval] <= 2'b11; halt_fsm_state <= 2'b11;
                        end else begin
                            halt_fsm_state <= 2'b10;
                        end
                    end
                    2'b11: begin // EXIT_PENDING (sequential exit verification)
                        if (far_hi_w && (e_k < E_TH_LOW)) begin
                            bram_fsm_st[b_eval] <= 2'b00; halt_fsm_state <= 2'b00;
                        end else if (e_k >= E_TH_HIGH) begin
                            bram_fsm_st[b_eval] <= 2'b01; halt_fsm_state <= 2'b01;
                        end else begin
                            halt_fsm_state <= 2'b11;
                        end
                    end
                    default: begin
                        bram_fsm_st[b_eval] <= 2'b00; halt_fsm_state <= 2'b00;
                    end
                endcase
            end
        end
    end
endmodule
