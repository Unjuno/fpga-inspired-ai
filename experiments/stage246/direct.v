// One clock to consume an ID and commit the prior lookup, one to read.
// Clear valid bits on the first ID. RAM contents never need clearing.
module tier #(parameter B=6,W=16,SERIAL=0)(
  input clk,start,first,allow_write,enough,
  input [B:0] clear_count,input [10:0] token,input [B-1:0] addr,input [W-1:0] tag,
  output hit,output [25:0] pair);
(* ram_style="block" *) reg [W+25:0] ram[0:(1<<B)-1];
reg [(1<<B)-1:0] valid;
reg [W+25:0] row;
assign pair = row[25:0];
assign hit = enough && (SERIAL ? row[14:13]!=0 : valid[addr]) && row[W+25:26]==tag;
wire [10:0] a = pair[25:15], b = pair[12:2];
wire [1:0] n = pair[14:13], m = pair[1:0];
wire [1:0] inc_n = n==3 ? 3 : n+1;
wire [1:0] inc_m = m==3 ? 3 : m+1;
wire [25:0] updated = !hit ? {token,2'd1,13'd0} :
  token==a ? {a,inc_n,b,m} :
  m!=0 && token==b ? {b,inc_m,a,n} : {token,2'd1,a,n};
always @(posedge clk) begin
  if(SERIAL && !clear_count[B]) ram[clear_count[B-1:0]] <= 0;
  else if(start && first) valid <= 0;
  else if(start && allow_write && enough) begin
    valid[addr] <= 1;
    ram[addr] <= {tag,updated};
  end
  row <= ram[addr];
end
endmodule

module direct #(parameter B=6, FOLD=1, SERIAL=0)(
  input clk,start,first,allow_write,input [10:0] token,
  output hit,output [25:0] pair);
reg [B:0] clear_count;
always @(posedge clk) begin
  if(start && first) clear_count <= 0;
  else if(!clear_count[B]) clear_count <= clear_count+1;
end
reg [10:0] x,y,z;
reg [1:0] depth;
always @(posedge clk) if(start) begin
  x <= y; y <= z; z <= token;
  depth <= first ? 1 : depth==3 ? 3 : depth+1;
end
function [B-1:0] mix;
  input [10:0] id;
  input integer shift;
  begin mix = (id << shift) ^ (id >> (B-shift)); end
endfunction
wire [B-1:0] i2 = FOLD ? mix(y,0)^mix(z,3) : y+(z<<3);
wire [B-1:0] i3 = FOLD ? mix(x,0)^mix(y,3)^mix(z,6%B) : x+(y<<3);
wire h2,h3;
wire [25:0] v2,v3;
tier #(B,22-B,SERIAL) t2(clk,start,first,allow_write,depth>=2,clear_count,token,i2,{y[10:B],z},h2,v2);
tier #(B,33-B,SERIAL) t3(clk,start,first,allow_write,depth>=3,clear_count,token,i3,{x[10:B],y,z},h3,v3);
assign hit = h3 || h2;
assign pair = h3 ? v3 : v2;
endmodule
