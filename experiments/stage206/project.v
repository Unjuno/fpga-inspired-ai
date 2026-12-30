module project(input clk,start,input [31:0] x,output reg load,
               output reg [3:0] slot,output reg signed [32:0] projection);
(* ram_style="block" *) reg [23:0] weights[0:383];
initial $readmemh("projection.hex",weights);
reg [8:0] count;
wire [8:0] addr = start ? 0 : count;
reg [23:0] word_in;
reg signed [7:0] act;
reg [8:0] a1,a2;
reg signed [15:0] prod0,prod1,prod2;
reg signed [21:0] acc[0:11];
reg signed [21:0] selected;
reg valid;
reg [3:0] index;
always @(posedge clk) begin
  if(start || count<400) count <= addr+1;
  word_in <= weights[addr];
  act <= x[8*addr[3:2]+:8];
  a1 <= addr; a2 <= a1;
  prod0 <= act*$signed(word_in[7:0]);
  prod1 <= act*$signed(word_in[15:8]);
  prod2 <= act*$signed(word_in[23:16]);
  if(a2<384) begin
    acc[a2[1:0]] <= (a2<4 ? 22'sd0 : acc[a2[1:0]]) + prod0;
    acc[4+a2[1:0]] <= (a2<4 ? 22'sd0 : acc[4+a2[1:0]]) + prod1;
    acc[8+a2[1:0]] <= (a2<4 ? 22'sd0 : acc[8+a2[1:0]]) + prod2;
  end
  valid <= addr>=386 && addr<398;
  index <= 397-addr;
  if(addr>=386 && addr<398) selected <= acc[397-addr];
  slot <= index;
  load <= valid && !start;
  projection <= selected * MULT;
end
endmodule
