// The coefficient stream is already packed in the selected order.
// One four-component activation group and a beat index arrive per cycle.
module feed(input clk,input reset,input valid,input [6:0] beat,
            input [31:0] group_x,input [23:0] weights,
            output result,output [59:0] sums);
reg [31:0] held;
reg [6:0] index;
reg [23:0] coef;
reg live;
always @(posedge clk) begin
    live<=valid && !reset;
    index<=beat;
    held<=group_x;
    coef<=weights;
end
wire [1:0] select;
SELECTOR
wire [7:0] chosen=held[8*select +: 8];
dot mac(clk,reset,live,index[1:0]==0,index[1:0]==3,chosen,coef,result,sums);
endmodule
