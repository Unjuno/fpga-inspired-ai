// The history holds only emitted continuation IDs, newest first.
// Clear before the first prediction. Query on cycles without a push.
module veto(input clk,clear,push,input [10:0] token,candidate,
            output reg forbidden);
reg [10:0] hist[0:7];
reg [3:0] depth;
wire [5:0] same;
genvar g;
generate for(g=0;g<6;g=g+1) begin: compare
  assign same[g] = depth>=g+3 && hist[1]==hist[g+2] &&
                   hist[0]==hist[g+1] && candidate==hist[g];
end endgenerate
integer i;
always @(posedge clk) begin
  if(clear) depth <= 0;
  else if(push) begin
    if(depth<8) depth <= depth+1;
    hist[0] <= token;
    for(i=1;i<8;i=i+1) hist[i] <= hist[i-1];
  end
  forbidden <= |same;
end
endmodule
