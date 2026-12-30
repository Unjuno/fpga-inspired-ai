module top(input clk,start,first,input [10:0] observed,input [31:0] x,
           output [10:0] winner,output done);
wire [10:0] base,suggestion;
wire hit,finished;
reg [2:0] phase;
reg busy;
always @(posedge clk) begin
  phase <= start ? 3'b001 : {phase[1:0],1'b0};
  if(start) busy <= 0;
  else if(phase[2]) busy <= !hit;
  else if(finished) busy <= 0;
end
wire launch = phase[2] && !hit;
model head(clk,launch,x,base,finished);
cache memo(clk,start,first,observed,hit,suggestion);
assign winner = hit ? suggestion : base;
assign done = (phase[2] && hit) || (busy && finished);
endmodule
