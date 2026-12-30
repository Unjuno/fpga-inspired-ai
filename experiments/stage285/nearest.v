// Stream 96 feature bytes and sign flags. Insertions move older tags
// one lane up. Queries return age zero for the newest tag.
module nearest #(parameter B=8)(
 input clk,valid,insert,first,input [6:0] addr,input [7:0] value,input sign_bit,
 output reg done,output [1:0] age,output [14:0] distance);
(* ram_style="block" *) reg [4*B-1:0] mem[0:95];
reg [4*B-1:0] row;
reg [B-1:0] x;
reg [6:0] pos;
reg pending,write_tag;
reg [3:0] occupied;
reg [14:0] sums[0:3];
wire [16:0] ranked[0:3];
genvar i;
generate for(i=0;i<4;i=i+1) begin: lanes
  wire [B-1:0] y = row[B*i+:B];
  wire [B-1:0] delta = x>=y ? x-y : y-x;
  always @(posedge clk) if(pending && !write_tag)
    sums[i] <= pos==0 ? delta : sums[i]+delta;
  assign ranked[i] = occupied[i] ? {sums[i],i[1:0]} : 17'h1ffff;
end endgenerate
wire [16:0] a = ranked[0]<ranked[1] ? ranked[0] : ranked[1];
wire [16:0] b = ranked[2]<ranked[3] ? ranked[2] : ranked[3];
assign {distance,age} = a<b ? a : b;
always @(posedge clk) begin
  pending <= valid;
  pos <= addr;
  write_tag <= insert;
  row <= mem[addr];
  x <= B==1 ? sign_bit : value ^ 8'h80;
  done <= pending && pos==95;
  if(valid && first && addr==0) occupied <= 0;
  if(pending && write_tag) begin
    mem[pos] <= {row[3*B-1:0],x};
    if(pos==95) occupied <= {occupied[2:0],1'b1};
  end
end
endmodule
