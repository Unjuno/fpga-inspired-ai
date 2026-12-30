// Two-bit streak of accepted cache predictions. A forced miss also
// clears the streak. Every observed transition updates both eligible tiers.
module cache(input clk,start,first,input [10:0] observed,
             output hit,output [10:0] suggestion);
wire raw;
reg [1:0] used;
fifo_tables tables(clk,start,first,observed,raw,suggestion);
always @(posedge clk) if(start) begin
  if(first || !hit) used <= 0;
  else used <= used+1;
end
assign hit = raw && used<2;
endmodule
