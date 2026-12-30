// Shared ingress buffer moves one eligible descriptor into a one-slot bank.
// The issue block returns a vector of banks accepting a replacement.
module hybrid #(parameter H=6)(
    input clk,input reset,input push,input [9:0] item,output ready,
    output issue,output [9:0] picked,input done,input [2:0] retired);
reg [9:0] q[0:H-1];
reg [5:0] count;
wire [5:0] space;
wire [H-1:0] eligible,advance;
reg [9:0] transfer;
wire move=advance[H-1];
wire unused;
window output_banks(clk,reset,move,transfer,unused,issue,picked,done,retired,space);
integer i;
always @* begin
    transfer=0;
    for(i=H-1;i>=0;i=i-1)
        if(eligible[i]) transfer=q[i];
end
assign ready=count<H || move;
wire [5:0] tail=count-move;
always @(posedge clk) begin
    if(reset) count<=0;
    else count<=tail+(push && ready);
end
genvar k;
generate for(k=0;k<H;k=k+1) begin: ingress
    assign eligible[k]=count>k && space[q[k][2:0]];
    assign advance[k]=|eligible[k:0];
    always @(posedge clk) begin
        if(push && ready && tail==k) q[k]<=item;
        else if(k<H-1 && advance[k]) q[k]<=q[(k+1)%H];
    end
end endgenerate
endmodule
