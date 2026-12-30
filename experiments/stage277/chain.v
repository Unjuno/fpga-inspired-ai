// Each stage retains one rank for every bank and passes the smaller
// key downstream. A zero key is the least possible signed-score/ID key.
module selector #(parameter W=4)(
  input clk,valid,first,input [10:0] id,input [20:0] score,
  input [4:0] probe,output reg [10:0] winner,output [20:0] cutoff);
localparam B=32/W;
wire [31:0] stream[0:W];
wire [W:0] active,start;
wire [10:0] answers[0:31];
assign stream[0] = {~score[20],score[19:0],~id};
assign active[0] = valid;
assign start[0] = first;
genvar r,b;
generate for(r=0;r<W;r=r+1) begin: rank
  reg [31:0] held[0:B-1];
  reg [31:0] loser;
  reg fire,reset;
  wire [31:0] incoming = stream[r];
  wire [4:0] slot = (~incoming[4:0]) & (B-1);
  wire [31:0] previous = start[r] ? 0 : held[slot];
  wire replace = incoming>previous;
  for(b=0;b<B;b=b+1) begin: bank
    assign answers[r*B+b] = ~held[b][10:0];
    always @(posedge clk) if(active[r]) begin
      if(slot==b && replace) held[b] <= incoming;
      else if(start[r]) held[b] <= 0;
    end
  end
  always @(posedge clk) begin
    fire <= active[r];
    reset <= start[r];
    loser <= replace ? previous : incoming;
  end
  assign active[r+1] = fire;
  assign start[r+1] = reset;
  assign stream[r+1] = loser;
end endgenerate
reg [20:0] rejected;
always @(posedge clk) begin
  if(active[W] && (start[W] || stream[W][31:11]>rejected))
    rejected <= stream[W][31:11];
  winner <= answers[probe];
end
assign cutoff = {~rejected[20],rejected[19:0]};
endmodule
