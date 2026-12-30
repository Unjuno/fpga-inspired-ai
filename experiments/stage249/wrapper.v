module top(input clk,start,first,prefill,predict,input [10:0] observed,input [31:0] x,
           output [10:0] winner,output done);
wire [10:0] base;
wire [25:0] pair;
wire hit,finished;
reg [1:0] phase;
reg busy;
wire has_second = pair[1:0]!=0;
wire two = hit && has_second && !(pair[14:13]==1 && pair[1:0]==1);
wire single_hit = hit && !has_second;
wire launch = phase[1] && predict && !single_hit;
always @(posedge clk) begin
  phase <= start ? 2'b01 : {phase[0],1'b0};
  if(start) busy <= 0;
  else if(phase[1]) busy <= launch;
  else if(finished) busy <= 0;
end
direct #(.B(8),.SERIAL(1)) memo(clk,start,first,prefill,observed,hit,pair);
model head(clk,launch,x,two,pair[25:15],pair[12:2],base,finished);
assign winner = single_hit ? pair[25:15] : base;
assign done = (phase[1] && predict && single_hit) || (busy && finished);
endmodule
