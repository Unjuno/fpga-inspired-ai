// One candidate per transaction. The stream source advances on each
// active clock, restarting at column zero after done.
module top(input clk, start, input signed [21:0] gap,
           input signed [43:0] term, bound,
           output reg done, rejected, output reg signed [43:0] score);
reg signed [43:0] acc;
reg [3:0] col;
wire signed [43:0] sum = acc + term;
wire signed [43:0] optimistic = acc + bound;
wire stop_now = STOP_RULE;
always @(posedge clk) begin
  if(start) begin
    acc <= $signed({gap,16'b0});
    col <= 0;
    done <= 0;
    rejected <= 0;
  end else if(!done) begin
    done <= stop_now || col==11;
    rejected <= stop_now;
    score <= sum;
    acc <= sum;
    col <= col+1;
  end
end
endmodule
