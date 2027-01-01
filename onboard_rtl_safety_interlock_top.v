// ========================================================================================
// MODULE 2: onboard_rtl_safety_interlock_top.v | IEEE 1364-2005 Onboard Safety Interlock
// Target:   Artix-7 class architectural bound (xc7a35ticsg324-1L) | f_clk = 100.0 MHz
// Latency:  69 Clock Cycles (690.0 ns): 64-bit TDMA/CRC-16(64) + Gate(1) + TMR/Sep(1)
//           + Bin-Domain ROM LUT(1) + Comparator/WD(1) + Opto Drive(1)
// Note:     Async RF transceiver pins must pass a 2-FF synchronizer / SPI-FIFO bridge
//           before driving tdma_bit_in, tdma_bit_strobe, and tdma_frame_start.
// ========================================================================================
`timescale 1ns / 1ps

module onboard_rtl_safety_interlock_top #(
    parameter [7:0]  LOCAL_SECTOR_ID = 8'h01,
    parameter [12:0] MAX_SLOT_JUMP   = 13'd64,
    parameter [18:0] LINK_TIMEOUT_CY = 19'd300000 // 3.0 ms at 100.0 MHz
)(
    input  wire        clk_100m,             // 100.0 MHz synchronous master clock
    input  wire        rst_n,                // Active-low synchronous hardware reset
    input  wire        tdma_bit_in,          // Post-sync 64-bit payload + CRC-16 stream
    input  wire        tdma_bit_strobe,      // Synchronous burst strobe (64 cycles)
    input  wire        tdma_frame_start,     // Asserted on 0xD391 sync-word lock
    input  wire        pipe_stage_heartbeat, // Internal RTL stage-valid heartbeat
    input  wire [12:0] k_loco_in,            // Local locomotive gauge-bin coordinate
    input  wire  [9:0] v_train_in,           // 10-bit velocity (0.5 km/h steps)
    input  wire  [1:0] mu_rail_in,           // 2-bit rail-adhesion selector (00..11)
    output reg         y_brake_out,          // Active-HIGH emergency brake trigger
    output reg         safety_ok_opto_anode  // Active-HIGH drive to optocoupler LED
);

    // --- STAGE 5: 64-Bit TDMA Deserializer & Serial LFSR CRC-16-CCITT (64 + 1 cycles) ---
    reg [63:0] rx_shift;
    reg [15:0] crc_lfsr;
    reg  [6:0] bit_cnt;
    reg        frame_done_pulse;
    reg        first_frame_seen;
    reg [12:0] k_obs_rx, slot_rx;
    reg  [1:0] fsm_rx;
    reg        s1_rx, s2_rx, crc_ok_latched;

    wire        crc_fb            = crc_lfsr[15] ^ tdma_bit_in;
    wire        crc_syndrome_zero = (crc_lfsr == 16'h0000);
    wire  [7:0] rx_sector         = rx_shift[63:56];
    wire [12:0] rx_slot           = rx_shift[28:16];
    wire [12:0] slot_diff         = rx_slot - slot_rx;
    wire        slot_fresh        = (!first_frame_seen) ||
                                    ((slot_diff != 13'd0) && (slot_diff <= MAX_SLOT_JUMP));
    wire        frame_valid_fresh = crc_syndrome_zero &&
                                    (rx_sector == LOCAL_SECTOR_ID) && slot_fresh;

    // --- STAGE 6: 2-of-3 Voter, Bin-Domain ROM LUT, Comparator & Watchdog (4 cycles) ---
    // ROM stores fail-safe bin threshold k_min = ceil(d_min / 4.901239 m)
    reg [15:0] rom_kinematic_lut [0:4095];
    initial $readmemh("kinematic_rom_4096x16.hex", rom_kinematic_lut);

    reg        g_vote_c96, g_vote_c97, seen_c96, seen_c97, wd_ok_c98;
    reg [12:0] abs_dk_c96, abs_dk_c97;
    reg [15:0] k_min_c97;
    reg  [1:0] wd_pipe_cnt;                  // 3-cycle (30.0 ns) pipeline stall watchdog
    reg [18:0] wd_link_cnt;                  // 300,000-cycle (3.0 ms) TDMA link watchdog

    wire        s3_fsm_verified = crc_ok_latched && (fsm_rx != 2'b00);
    wire [12:0] abs_dk_w = (k_obs_rx >= k_loco_in) ? (k_obs_rx - k_loco_in)
                                                   : (k_loco_in - k_obs_rx);

    always @(posedge clk_100m) begin
        if (!rst_n) begin
            rx_shift <= 64'd0; crc_lfsr <= 16'hFFFF; bit_cnt <= 7'd0;
            frame_done_pulse <= 1'b0; first_frame_seen <= 1'b0;
            k_obs_rx <= 13'd0; slot_rx <= 13'd0; fsm_rx <= 2'b00;
            s1_rx <= 1'b0; s2_rx <= 1'b0; crc_ok_latched <= 1'b0;
            g_vote_c96 <= 1'b0; g_vote_c97 <= 1'b0;
            seen_c96   <= 1'b0; seen_c97   <= 1'b0; wd_ok_c98 <= 1'b0;
            abs_dk_c96 <= 13'd0; abs_dk_c97 <= 13'd0; k_min_c97 <= 16'hFFFF;
            wd_pipe_cnt <= 2'd0; wd_link_cnt <= LINK_TIMEOUT_CY;
            y_brake_out <= 1'b1; safety_ok_opto_anode <= 1'b0; // Fail-safe reset state
        end else begin
            // Cycles 31..94: 64-bit post-sync burst deserialization + streaming CRC-16
            if (tdma_frame_start) begin
                bit_cnt <= 7'd0; crc_lfsr <= 16'hFFFF; frame_done_pulse <= 1'b0;
            end else if (tdma_bit_strobe && (bit_cnt < 7'd64)) begin
                rx_shift         <= {rx_shift[62:0], tdma_bit_in};
                bit_cnt          <= bit_cnt + 7'd1;
                frame_done_pulse <= (bit_cnt == 7'd63);
                crc_lfsr         <= {crc_lfsr[14:12], crc_lfsr[11] ^ crc_fb,
                                     crc_lfsr[10:5],  crc_lfsr[4]  ^ crc_fb,
                                     crc_lfsr[3:0],   crc_fb};
            end else begin
                frame_done_pulse <= 1'b0;
            end

            // Cycle 95: Gate latch on zero CRC-16, matching sector ID, & fresh slot ID
            if (frame_done_pulse && frame_valid_fresh) begin
                k_obs_rx         <= rx_shift[55:43];
                s1_rx            <= rx_shift[42];
                s2_rx            <= rx_shift[41];
                fsm_rx           <= rx_shift[40:39];
                slot_rx          <= rx_slot;
                first_frame_seen <= 1'b1;
                crc_ok_latched   <= 1'b1;
            end else if (frame_done_pulse) begin
                crc_ok_latched   <= 1'b0;
            end

            // Dual-supervision watchdogs (30 ns pipeline stall; 3.0 ms link loss)
            wd_pipe_cnt <= pipe_stage_heartbeat ? 2'd0 :
                           ((wd_pipe_cnt == 2'd3) ? 2'd3 : wd_pipe_cnt + 2'd1);
            wd_link_cnt <= (frame_done_pulse && frame_valid_fresh) ? 19'd0 :
                           ((wd_link_cnt == LINK_TIMEOUT_CY) ? LINK_TIMEOUT_CY
                                                             : wd_link_cnt + 19'd1);

            // Cycle 96: 2-of-3 multi-criterion consensus voter & bin separation
            g_vote_c96 <= (s1_rx && s2_rx) || (s2_rx && s3_fsm_verified) ||
                          (s1_rx && s3_fsm_verified);
            abs_dk_c96 <= abs_dk_w;
            seen_c96   <= first_frame_seen;

            // Cycle 97: Single-cycle 4096x16-bit bin-domain kinematic ROM lookup
            g_vote_c97 <= g_vote_c96;
            abs_dk_c97 <= abs_dk_c96;
            k_min_c97  <= rom_kinematic_lut[{v_train_in, mu_rail_in}];
            seen_c97   <= seen_c96;

            // Cycle 98: Fail-safe bin-domain comparison & self-footprint guard (> 2 bins)
            y_brake_out <= g_vote_c97 && (abs_dk_c97 > 13'd2) &&
                           ({3'd0, abs_dk_c97} <= k_min_c97);
            wd_ok_c98   <= seen_c97 && (wd_pipe_cnt < 2'd3) &&
                           (wd_link_cnt < LINK_TIMEOUT_CY);

            // Cycle 99: Unidirectional optocoupler anode fail-safe output register
            safety_ok_opto_anode <= (~y_brake_out) && wd_ok_c98;
        end
    end
endmodule
