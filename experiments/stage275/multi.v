// Fixed total of 32 winners. Compare each incoming key against all
// residents of its bank in parallel, then shift only displaced ranks.
module selector #(parameter W=2)(
  input clk,valid,first,input [10:0] id,input [20:0] score,
  input [4:0] probe,output [10:0] winner,output [20:0] cutoff);
localparam B=32/W, A=$clog2(B);
(* ram_style="block" *) reg [32*W-1:0] bank[0:B-1];
reg [A-1:0] address,slot,prior_slot;
reg [31:0] ranked,entry;
reg [32*W-1:0] old,prior;
reg stage1,stage2,begin1,begin2,wrote;
reg [B-1:0] seen;
reg [20:0] rejected,delayed;
reg pending,clear;
reg [4:0] readback;
wire [32*W-1:0] incumbent = wrote && prior_slot==slot ? prior : old;
wire occupied = !begin2 && seen[slot];
wire [32*W-1:0] kept;
wire [W-1:0] take;
genvar i;
generate for(i=0;i<W;i=i+1) begin: rank
  wire [31:0] resident = occupied ? incumbent[32*i+:32] : 0;
  assign take[i] = entry>resident;
  if(i==0) assign kept[31:0] = take[0] ? entry : resident;
  else assign kept[32*i+:32] = !take[i] ? resident :
                   take[i-1] ? rank[i-1].resident : entry;
end endgenerate
// A zero key is also the worst legal rank. Each full frame supplies
// at least 64 distinct IDs per bank, so padding never survives readback.
wire [20:0] lost = take[W-1] ? incumbent[32*W-1-:21] : entry[31:11];
always @(posedge clk) begin
  address <= id[A-1:0];
  ranked <= {~score[20],score[19:0],~id};
  stage1 <= valid;
  begin1 <= first;
  old <= bank[stage1 ? address : probe[A-1:0]];
  readback <= probe>>A;
  entry <= ranked;
  slot <= address;
  stage2 <= stage1;
  begin2 <= begin1;
  wrote <= stage2;
  pending <= stage2 && occupied;
  clear <= stage2 && begin2;
  delayed <= lost;
  if(clear) rejected <= 0;
  else if(pending && delayed>rejected) rejected <= delayed;
  if(stage2) begin
    bank[slot] <= kept;
    prior <= kept;
    prior_slot <= slot;
    if(begin2) seen <= {{(B-1){1'b0}},1'b1} << slot;
    else seen[slot] <= 1;
  end
end
assign winner = ~old[32*readback+:11];
assign cutoff = {~rejected[20],rejected[19:0]};
endmodule
