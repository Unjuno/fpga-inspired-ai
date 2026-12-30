// Stream 24 groups of 16 signed projections, in group-major order.
// Keep candidate maximum and anchor cutoff stable through the drain.
// Wait for done before starting the next position.
module bound #(parameter S=0)(
 input clk,valid,first,input [8:0] addr,input signed [15:0] value,
 input signed [20:0] best,cutoff,
 output reg done,accept,output reg signed [21:0] total);
(* ram_style="block" *) reg [15-S:0] mem[0:1023];
reg bank;
wire read_bank = first ? 0 : bank;
reg [15-S:0] old;
reg signed [15:0] x;
reg [8:0] pos;
reg pending,reset_window;
wire signed [15:0] previous = old << S;
wire signed [16:0] delta = $signed({x[15],x})-$signed({previous[15],previous});
reg signed [16:0] peak;
wire signed [16:0] next_peak = (pos[3:0]==0 || delta>peak) ? delta : peak;
reg signed [21:0] sum;
wire signed [21:0] next_sum = sum + next_peak;
wire signed [22:0] upper = $signed({cutoff[20],cutoff[20],cutoff}) + $signed({total[21],total});
wire certified = !reset_window && $signed({best[20],best[20],best}) > upper;
reg finish;
always @(posedge clk) begin
  if(valid) mem[{~read_bank,addr}] <= value[15:S];
  old <= mem[{read_bank,addr}];
  pending <= valid;
  pos <= addr;
  x <= value;
  if(valid && addr==0) begin
    reset_window <= first;
    if(first) bank <= 0;
    sum <= 0;
  end
  if(pending) begin
    peak <= next_peak;
    if(pos[3:0]==15) sum <= next_sum;
    if(pos==383) total <= next_sum;
  end
  finish <= pending && pos==383;
  done <= finish;
  if(finish) begin
    accept <= certified;
    if(!certified) bank <= ~bank;
  end
end
endmodule
