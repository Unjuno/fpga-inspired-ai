module top(input clk,start,first,input [10:0] observed,input [31:0] x,
           output [10:0] winner,output done);
wire [10:0] base;
wire [25:0] pair;
wire hit,finished;
reg [3:0] phase;
reg busy;
wire two = hit && pair[1:0]!=0;
wire single_hit = hit && !two;
wire launch = phase[3] && !single_hit;
always @(posedge clk) begin
  phase <= start ? 4'b0001 : {phase[2:0],1'b0};
  if(start) busy <= 0;
  else if(phase[3]) busy <= !single_hit;
  else if(finished) busy <= 0;
end
candidates memo(clk,start,first,observed,hit,pair);
model head(clk,launch,x,two,pair[25:15],pair[12:2],base,finished);
assign winner = single_hit ? pair[25:15] : base;
assign done = (phase[3] && single_hit) || (busy && finished);
endmodule
