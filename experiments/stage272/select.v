// Keep one winner per bank and the maximum score among all losers.
// A legal frame contains every ID exactly once. Drain before readback.
module selector #(parameter ROM=0)(
  input clk,valid,first,input [10:0] id,input [20:0] score,
  input [4:0] probe,output [10:0] winner,output [20:0] cutoff);
(* ram_style="block" *) reg [4:0] mapping[0:2047];
initial $readmemh("map.hex",mapping);
(* ram_style="block" *) reg [31:0] bank[0:31];
reg [4:0] address,slot,prior_slot;
reg [31:0] ranked,entry,old,prior;
reg stage1,stage2,begin1,begin2,wrote;
reg [31:0] seen;
reg [20:0] rejected;
wire [31:0] incumbent = wrote && prior_slot==slot ? prior : old;
wire occupied = !begin2 && seen[slot];
wire take = !occupied || entry>incumbent;
wire [31:0] kept = take ? entry : incumbent;
wire [20:0] lost = take ? incumbent[31:11] : entry[31:11];
always @(posedge clk) begin
  address <= ROM ? mapping[id] : id[4:0];
  ranked <= {~score[20],score[19:0],~id};
  stage1 <= valid;
  begin1 <= first;
  old <= bank[stage1 ? address : probe];
  entry <= ranked;
  slot <= address;
  stage2 <= stage1;
  begin2 <= begin1;
  wrote <= stage2;
  if(stage2) begin
    bank[slot] <= kept;
    prior <= kept;
    prior_slot <= slot;
    if(begin2) begin
      seen <= 32'd1 << slot;
      rejected <= 0;
    end else begin
      seen[slot] <= 1;
      if(occupied && lost>rejected) rejected <= lost;
    end
  end
end
assign winner = ~old[10:0];
assign cutoff = {~rejected[20],rejected[19:0]};
endmodule
