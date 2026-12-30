// Both submodules track the same outstanding contexts.
module combined(input clk,input reset,input push,input [9:0] item,output ready,
    input done,input [2:0] retired,input [1:0] selected,input [13:0] sample,
    output grant,output [2:0] tag,output [1:0] arm,output probe,output reg [6:0] id);
wire issue,can_issue;
wire [9:0] picked;
reg [6:0] saved;
window queue(clk,reset,push,item,ready,issue,picked,done,retired);
split #(.W(14)) history(clk,reset,issue,picked[2:0],can_issue,grant,tag,arm,probe,
                         done,retired,selected,sample);
always @(posedge clk) begin
    saved<=picked[9:3];
    id<=saved;
end
endmodule
