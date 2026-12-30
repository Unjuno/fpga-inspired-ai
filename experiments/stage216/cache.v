// Pulse start once per prediction. At a window boundary assert first.
// Otherwise provide only the previous position's observed target.
module cache(input clk,start,first,input [10:0] observed,
             output reg hit,output reg [10:0] suggestion);
(* ram_style="block" *) reg [25:0] ram[0:255];
reg [8:0] clear_count;
reg [10:0] older,recent;
reg [1:0] depth;
reg [25:0] entry;
reg pending,check;
wire [7:0] address = older[7:0]+{recent[4:0],3'b0};
wire [13:0] tag = {older[10:8],recent};
wire clear = clear_count<256;
always @(posedge clk) begin
  if(start && first) clear_count <= 0;
  else if(clear) clear_count <= clear_count+1;
  if(clear) ram[clear_count[7:0]] <= 0;
  else if(start && !first && depth==2) ram[address] <= {1'b1,tag,observed};
  if(start) begin
    older <= recent;
    recent <= observed;
    depth <= first ? 0 : depth==2 ? 2 : depth+1;
  end
  pending <= start && !first && depth>=1;
  check <= pending;
  entry <= ram[address];
  if(start) hit <= 0;
  else if(check) begin
    hit <= entry[25] && entry[24:11]==tag;
    suggestion <= entry[10:0];
  end
end
endmodule
