// External combinational operand read indexed by address on accepted beats.
module joined(input clk,input reset,input [1:0] req,input [9:0] id0,id1,
              output [1:0] grant,input [31:0] din,output [11:0] address,
              output result,output reg [9:0] tag,output [59:0] sums);
wire ready,issue;
wire [9:0] job;
reg [9:0] active;
reg [1:0] beat;
wire service=ready && beat==0;
dispatch queue(clk,reset,req,id0,id1,service,grant,issue,job);
wire valid=issue || beat!=0;
assign address={beat==0 ? job : active,beat};
wire [31:0] unused;
head engine(clk,reset,valid,beat==0,beat==3,din,ready,unused,result,sums);
always @(posedge clk) begin
    if(reset) begin beat<=0; active<=0; tag<=0; end
    else if(valid && ready) begin
        if(beat==0) active<=job;
        if(beat==3) tag<=active;
        beat<=beat+1;
    end
end
endmodule
