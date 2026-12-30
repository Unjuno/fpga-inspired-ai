// Each transaction rotates all four tags through one full revolution.
// Insertions replace each outgoing byte with the corresponding younger byte.
module nearest #(parameter W=32)(
 input clk,valid,insert,first,last,input [7:0] x,
 output reg done,output reg [1:0] age,output reg [6:0] distance);
reg [3:0] occupied;
reg finish;
wire [8:0] rank_key[0:3];
wire [7:0] outgoing[0:4];
assign outgoing[0] = x;
genvar i;
generate for(i=0;i<4;i=i+1) begin: lane
  reg [W-1:0] tag;
  reg [6:0] sum;
  assign outgoing[i+1] = tag[7:0];
  wire [7:0] incoming = insert ? outgoing[i] : tag[7:0];
  wire [7:0] diff = tag[7:0]^x;
  wire [3:0] pop = diff[0]+diff[1]+diff[2]+diff[3]+diff[4]+diff[5]+diff[6]+diff[7];
  always @(posedge clk) begin
    if(valid) tag <= ({incoming,tag} >> 8);
    if(finish) sum <= 0;
    else if(valid && !insert) sum <= sum+pop;
  end
  assign rank_key[i] = occupied[i] ? {sum,i[1:0]} : 9'h1ff;
end endgenerate
wire [8:0] a = rank_key[0]<rank_key[1] ? rank_key[0] : rank_key[1];
wire [8:0] b = rank_key[2]<rank_key[3] ? rank_key[2] : rank_key[3];
always @(posedge clk) begin
  finish <= valid && last;
  done <= finish;
  if(valid && insert && last) occupied <= first ? 1 : {occupied[2:0],1'b1};
  if(finish) {distance,age} <= a<b ? a : b;
end
endmodule
