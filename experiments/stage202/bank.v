module top(input clk,start,load,input [3:0] slot,input signed [32:0] projection,
           input signed [21:0] gap,input [8:0] row,
           output done,rejected,output signed [43:0] score);
(* ram_style="block" *) reg signed [7:0] coeff [0:5207];
initial $readmemh("coeff.hex",coeff);
reg signed [32:0] x [0:11];
reg signed [43:0] thresholds [0:11];
reg [3:0] next;
wire [3:0] addr = start ? 0 : next;
reg signed [7:0] weight;
reg signed [32:0] p;
reg signed [43:0] limit;
reg signed [7:0] extreme;
always @* begin
  case(slot)
    EXTREMA
    default: extreme = 0;
  endcase
end
reg signed [32:0] pin;
reg signed [7:0] factor;
reg signed [40:0] product;
reg [3:0] s1,s2;
reg en1,en2;
reg signed [43:0] running;
wire signed [43:0] updated = (s2==11 ? 44'sd0 : running) - product;
always @(posedge clk) begin
  en1 <= load; en2 <= en1;
  s1 <= slot; s2 <= s1;
  pin <= projection;
  factor <= extreme;
  product <= pin*factor;
  if(load) x[slot] <= projection;
  if(en2) begin
    running <= updated;
    thresholds[s2] <= updated;
  end
  if(start) next <= 1;
  else if(next<11) next <= next+1;
  weight <= coeff[row*12+addr];
  p <= x[addr];
  limit <= thresholds[addr];
end
lane engine(clk,start,gap,p,weight,limit,done,rejected,score);
endmodule
